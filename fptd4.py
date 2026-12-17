"""FPTD4: cyber-resilient federated physics-informed TD3 with attack-aware adaptive policy delay for
decentralised voltage control.

The model couples four parts that are trained and used together:

1. ``TFVDetector``  - time-frequency-visual false-data-injection detector: a discrete S-transform
   fingerprint of per-bus voltage and AC-residual windows classified by a small CNN into
   0 = normal, 1 = false demand, 2 = bus replacement, 3 = noise injection, 4 = data loss.
2. ``Sanitiser``    - redirected control (normal-condition recovery, fake-attack defense,
   exchange-attack defense): flagged records are replaced or de-biased using a moving average of
   trusted records, and the detector output becomes part of the controller state.
3. ``FPTD4Agent``   - TD3 whose actor learns a bounded residual on a bounded least-squares
   sensitivity action, with a cyber-aware reward, an attack-severity-dependent trust in the
   prior and an attack-aware adaptive policy-update delay.
4. ``Federation``   - sample-weighted federated averaging with a damped server step, top-k or
   public-mask sparsification and optional clip-and-noise differential privacy.

``FPTD4`` ties them together: ``fit_detector`` / ``calibrate`` / ``fit_controller`` train the
model, ``score_windows`` returns detector probabilities and ``reset`` / ``act`` / ``observe``
return control actions step by step.  ``evaluate`` scores closed-loop episodes.

The model does not contain a power-system simulator.  The grid enters through ``Grid`` (DER
placement and a voltage sensitivity matrix) and the plant through the small interface described
in ``Plant``.

Dependencies: numpy, scipy, torch.
"""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import lsq_linear

V_REF, V_LIM = 1.0, 0.05      # reference voltage and half-width of the admissible band [p.u.]
KS = 8                        # fast measurement samples per control step
NWIN = 32                     # detector window length in samples (NWIN // KS control steps)
N_CLASS = 5                   # normal + four attack categories
SEVERITY = np.array([0.0, 0.5, 0.75, 0.5, 1.0])   # severity score of each category


# ======================================================================================
# Grid and plant description
# ======================================================================================
@dataclass
class Grid:
    """Static description of the feeder as seen by the controller.

    der_bus    : (m,)  bus index of every controllable DER
    monitored  : (n,)  boolean mask of the voltage-monitored buses
    gq         : (n, m) voltage sensitivity to DER reactive power [p.u. per MVAr]
    s_rated    : DER apparent-power rating [MVA]
    """
    der_bus: np.ndarray
    monitored: np.ndarray
    gq: np.ndarray
    s_rated: float

    @property
    def n_bus(self): return int(self.gq.shape[0])

    @property
    def m(self): return int(self.gq.shape[1])


class Plant:
    """Interface expected from the physical system or its simulator (duck-typed).

    T                 number of control steps per episode
    reset(seed, **kw) start an episode and return the first measurement ``obs``
    step(a)           apply the action ``a`` in [-1, 1]^m (fraction of the instantaneous reactive
                      capability) and return ``(obs, info)``
    v_true            (n,) true bus voltages at the present time [p.u.]
    qlim              (m,) instantaneous reactive capability of each DER [MVAr]
    q_set             (m,) reactive set-point currently applied by each DER [MVAr]
    sensor_mask       optional (n,) boolean mask of metered buses

    ``obs`` is a dict of (n, KS) arrays: ``V`` voltage magnitude, ``P`` and ``Q`` normalised net
    injections, ``res`` voltage residual with respect to an AC estimate of the measured injections.
    ``info`` holds ``v_true`` (n,) the true voltages after the step (used for the reward and for
    scoring) and ``diverged`` (bool).
    """


# ======================================================================================
# Detector: S-transform + CNN
# ======================================================================================
_GAUSS = {}


def _gauss(n, lam):
    key = (n, lam)
    if key not in _GAUSS:
        m = np.fft.fftfreq(n, d=1.0 / n)
        g = [np.ones(n)]
        for k in range(1, n // 2 + 1):
            g.append(np.exp(-2 * np.pi ** 2 * m ** 2 / (lam * k ** 2)))
        _GAUSS[key] = np.array(g)
    return _GAUSS[key]


def s_transform_batch(x, lam=1.0):
    """Magnitude of the discrete S-transform of a batch of real signals.  x: (B, N) -> (B, N, N/2+1)."""
    b, n = x.shape
    spec = np.fft.fft(x, axis=1)
    g = _gauss(n, lam)
    out = np.empty((b, n, n // 2 + 1), dtype=np.float32)
    out[:, :, 0] = np.abs(x.mean(1, keepdims=True)) * np.ones((1, n))
    for k in range(1, n // 2 + 1):
        out[:, :, k] = np.abs(np.fft.ifft(np.roll(spec, -k, axis=1) * g[k], axis=1))
    return out


def make_images(vw, rw, use_res=True, lam=1.0, v_scale=20.0, r_scale=200.0):
    """Voltage and residual windows (B, N) -> detector input (B, C, N, N/2+1) with fixed scaling."""
    ch = [s_transform_batch((vw - V_REF) * v_scale, lam)]
    if use_res:
        ch.append(s_transform_batch(np.nan_to_num(rw, nan=0.2) * r_scale, lam))
    return np.stack(ch, 1).astype(np.float32)


class TFVNet(nn.Module):
    def __init__(self, in_ch=2, n_cls=N_CLASS, drop=0.3):
        super().__init__()
        self.f = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)))
        self.c = nn.Sequential(nn.Flatten(), nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.c(self.f(x))


def macro_f1(pred, y, k=N_CLASS):
    f = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        f.append(2 * p * r / max(p + r, 1e-9))
    return float(np.mean(f))


class TFVDetector:
    """Attack detector.  ``tau`` is the flag threshold: a bus is flagged when 1 - p(normal) > tau and is
    assigned its most probable attack category; ``tau=None`` uses the plain arg-max decision."""

    def __init__(self, use_res=True, lam=1.0, tau=0.9, seed=0, device="cpu"):
        self.use_res, self.lam, self.tau, self.seed, self.device = use_res, lam, tau, seed, device
        self.net = TFVNet(2 if use_res else 1).eval()

    # ---- fit
    def fit(self, vw, rw, y, val=None, epochs=12, lr=1e-3, batch=256, verbose=False):
        """vw, rw: (B, NWIN) voltage and residual windows, y: (B,) labels 0..4 (other labels are ignored).
        val: optional tuple (vw, rw, y); if given, the epoch with the best validation macro-F1 is kept."""
        torch.manual_seed(self.seed)
        keep = y < N_CLASS
        x = torch.tensor(make_images(vw[keep], rw[keep], self.use_res, self.lam)); yt = torch.tensor(y[keep])
        net = TFVNet(x.shape[1]).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        cnt = torch.bincount(yt, minlength=N_CLASS).float()
        w = (cnt.sum() / (N_CLASS * cnt.clamp(min=1))).to(self.device)
        best, best_sd = -1, None
        for ep in range(epochs):
            net.train(); perm = torch.randperm(len(yt))
            for i in range(0, len(yt), batch):
                idx = perm[i:i + batch]
                xb, yb = x[idx].to(self.device), yt[idx].to(self.device)
                loss = F.cross_entropy(net(xb), yb, weight=w)
                opt.zero_grad(); loss.backward(); opt.step()
            if val is not None:
                vv, vr, vy = val
                self.net = net
                kv = vy < N_CLASS
                f1 = macro_f1(self.predict_proba(vv[kv], vr[kv]).argmax(1), vy[kv])
                if f1 > best: best, best_sd = f1, {k: v.clone() for k, v in net.state_dict().items()}
                if verbose: print(ep, round(loss.item(), 3), round(f1, 4))
        if best_sd is not None: net.load_state_dict(best_sd)
        net.eval(); self.net = net.cpu()
        return self

    # ---- scoring
    @torch.no_grad()
    def predict_proba(self, vw, rw, batch=2048):
        """Class probabilities (B, 5) for windows vw, rw of shape (B, NWIN)."""
        self.net.to(self.device).eval()
        out = []
        for i in range(0, len(vw), batch):
            x = torch.tensor(make_images(vw[i:i + batch], rw[i:i + batch], self.use_res, self.lam)).to(self.device)
            out.append(F.softmax(self.net(x), 1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, N_CLASS))

    def decide(self, p):
        """Category decision (B,) from probabilities p (B, 5) under the current threshold."""
        if self.tau is None: return p.argmax(1)
        return np.where(1.0 - p[:, 0] > self.tau, 1 + p[:, 1:].argmax(1), 0)

    def predict(self, vw, rw):
        return self.decide(self.predict_proba(vw, rw))

    # ---- persistence
    def state_dict(self): return {k: v.cpu() for k, v in self.net.state_dict().items()}

    def load_state_dict(self, sd):
        self.net = TFVNet(2 if self.use_res else 1); self.net.load_state_dict(sd); self.net.eval(); return self


# ======================================================================================
# Redirected control (front-end of the controller)
# ======================================================================================
class Sanitiser:
    """Detector + redirected control.  For every control step ``observe`` returns the sanitised step record
    (3, n) = [voltage, P, Q] and updates the cyber state (category ``cat``, flag ``kappa``, effective
    severity ``sev_eff``, one-hot ``cvec``) used by the controller."""

    def __init__(self, detector, delta1=0.8, ma_len=5, severity=SEVERITY):
        self.det, self.delta1, self.ma_len, self.severity = detector, delta1, ma_len, np.asarray(severity, float)
        self.sev_eff, self.cat, self.kappa = 0.0, 0, 0
        self.cvec = np.zeros(5); self.cvec[0] = 1.0

    @staticmethod
    def _z(obs):
        return np.stack([obs["V"].mean(1), obs["P"].mean(1), obs["Q"].mean(1)])

    def reset(self, obs, sensor_mask=None):
        self.hv = [obs["V"]] * (NWIN // KS); self.hr = [obs["res"]] * (NWIN // KS)
        self.hist = [self._z(obs)] * self.ma_len
        self.cat, self.kappa, self.sev_eff = 0, 0, 0.0
        self.cvec = np.zeros(5); self.cvec[0] = 1.0
        self.n = obs["V"].shape[0]; self.flag = np.zeros(self.n, bool); self.pred = np.zeros(self.n, int)
        self.mask = sensor_mask

    def observe(self, obs):
        self.hv = (self.hv + [obs["V"]])[-(NWIN // KS):]; self.hr = (self.hr + [obs["res"]])[-(NWIN // KS):]
        z = self._z(obs)
        p = self.det.predict_proba(np.concatenate(self.hv, 1), np.concatenate(self.hr, 1))
        self.pred = self.det.decide(p); self.flag = self.pred > 0
        zs = z.copy(); base = np.mean(self.hist, 0)
        if self.flag.any():
            counts = np.bincount(self.pred[self.flag], minlength=5); counts[0] = 0
            self.cat = int(np.argmax(counts + 1e-3 * self.severity)); self.kappa = 1
            for i in np.where(self.flag)[0]:
                if self.pred[i] in (1, 3):      # fake-attack defense: remove the estimated offset
                    zs[:, i] = z[:, i] - self.delta1 * (z[:, i] - base[:, i])
                else:                           # normal-condition recovery / exchange-attack defense
                    zs[:, i] = base[:, i]
            self.sev_eff = float(self.severity[self.cat])
        else:
            self.cat, self.kappa, self.sev_eff = 0, 0, 0.0
        self.cvec = np.zeros(5); self.cvec[self.cat] = 1.0
        self.hist = (self.hist + [np.where(self.flag[None, :], base, z)])[-self.ma_len:]
        return self._apply_mask(zs)

    def _apply_mask(self, zs):
        """Unmetered buses are reported as nominal (V = 1, P = Q = 0)."""
        if self.mask is None or np.all(self.mask): return zs
        z = zs.copy(); z[0, ~self.mask] = V_REF; z[1:, ~self.mask] = 0.0
        return z

    def state_vec(self, zs):
        """[(V-1)/0.05, P, Q, one-hot category, flag] -> controller state of size 3n + 6."""
        zs = self._apply_mask(zs)
        s = np.concatenate([(zs[0] - V_REF) / V_LIM, zs[1], zs[2]])
        return np.concatenate([s, self.cvec, [self.kappa]]).astype(np.float32)


# ======================================================================================
# Physics prior: bounded least-squares sensitivity action
# ======================================================================================
def sensitivity_action(grid, v, q_set, qlim, ridge=1e-3):
    """argmin over a in [-1, 1]^m of ||S diag(qlim) a - e||^2 + ridge ||a||^2 for the voltage error e = V_ref - v,
    linearised around the present reactive set-point (the solution is the new action in units of qlim)."""
    mon = grid.monitored
    a_mat = grid.gq[mon] * qlim[None, :]
    rhs = V_REF - v[mon] + a_mat @ (q_set / qlim)
    mm = np.vstack([a_mat, math.sqrt(ridge) * np.eye(grid.m)]); b = np.concatenate([rhs, np.zeros(grid.m)])
    return lsq_linear(mm, b, bounds=(-1, 1)).x


# ======================================================================================
# Cyber-aware reward
# ======================================================================================
@dataclass
class RewardConfig:
    alpha_v: float = 1.0      # quadratic voltage penalty
    beta_v: float = 0.5       # band-violation penalty
    gamma_p: float = 0.3      # physics-guidance weight
    lam_a: float = 0.1        # action magnitude penalty
    lam_d: float = 0.05       # action change penalty
    mu_p: float = 0.5         # progress reward
    alpha_c: float = 1.0      # attack penalty
    beta_c: float = 0.2       # mitigation reward
    n0: float = 10.0          # reference number of buses for size-invariant scaling


def reward_terms(grid, v_true, a, a_prev, e_prev, kappa, cat, cfg, sev=None):
    mon = grid.monitored
    e = V_REF - v_true[mon]; en = float(np.linalg.norm(e)); nm = len(e)
    r_volt = -cfg.alpha_v * cfg.n0 * np.mean(e ** 2) - cfg.beta_v * cfg.n0 * np.mean(np.abs(e) > V_LIM)
    dv_pred = (grid.gq[mon] * grid.s_rated) @ a
    act = np.abs(e) > 0.002
    r_phys = cfg.gamma_p * (np.mean(np.sign(e[act]) * np.sign(dv_pred[act])) if act.any() else 0.0) * math.exp(-en)
    r_act = -cfg.lam_a * float(np.mean(a ** 2)) - cfg.lam_d * float(np.mean((a - a_prev) ** 2))
    r_prog = cfg.mu_p * cfg.n0 * max(0.0, e_prev - en) / math.sqrt(nm)
    s = SEVERITY[cat] * kappa if sev is None else sev
    r_cyb = (-cfg.alpha_c * kappa * s * en + cfg.beta_c * kappa * float(en < e_prev)) if kappa else 0.0
    return dict(volt=r_volt, phys=r_phys, act=r_act, prog=r_prog, cyber=r_cyb, en=en)


def total_reward(t):
    return t["volt"] + t["act"] + t["prog"] + t["phys"] + t["cyber"]


# ======================================================================================
# Agent
# ======================================================================================
class Actor(nn.Module):
    def __init__(self, sd, ad, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
                                 nn.Linear(h, ad), nn.Tanh())

    def forward(self, s): return self.net(s)


class Critic(nn.Module):
    def __init__(self, sd, ad, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd + ad, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, s, a): return self.net(torch.cat([s, a], -1))


class Buffer:
    def __init__(self, sd, ad, cap=100_000):
        self.s = np.zeros((cap, sd), np.float32); self.a = np.zeros((cap, ad), np.float32)
        self.r = np.zeros((cap, 1), np.float32); self.s2 = np.zeros((cap, sd), np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def push(self, s, a, r, s2):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i] = s, a, r, s2
        self.i = (self.i + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, bs, rng):
        ix = rng.integers(0, self.n, bs)
        return [torch.from_numpy(x[ix]) for x in (self.s, self.a, self.r, self.s2)]


class FPTD4Agent:
    """Twin-critic TD3 with a residual actor.

    action        a = clip(a_LS + (1 - w) * delta_res * u, -1, 1),  u = actor(state) in [-1, 1]^m
    prior trust   w = w0 * exp(-kappa_d * episode) * min(1, ||e|| / V_LIM) * (1 + h_slope * severity)
    actor loss    -Q / mean|Q| + u_reg * mean(u^2); the last actor layer starts at zero (the actor starts at the prior)
    policy delay  d_t = d_base + floor(d_extra * sigmoid(beta_eta (eta_t - eta_thr)) * severity), where eta_t is the
                  mean relative change of the critic loss over the last ten updates; ``delay_rule`` selects
                  'floor', 'round' or 'stoch' (actor updated with probability 1 / d_t, real-valued d_t)
    The state is [front-end state (3n + 6), a_LS (m)].
    """

    def __init__(self, grid, seed=0, lr=3e-4, gamma=0.99, polyak=0.005, hidden=256, d_base=2, d_extra=2, eta_thr=0.1,
                 beta_eta=10.0, delay_rule="floor", w0=0.25, kappa_d=0.001, h_slope=0.25, delta_res=0.2, u_reg=5.0,
                 ridge=1e-3, expl=0.2, policy_noise=0.2, noise_clip=0.5, batch=256, buffer=100_000):
        self.grid = grid; self.ad = grid.m; self.sd = 3 * grid.n_bus + 6 + grid.m
        torch.manual_seed(seed); self.rng = np.random.default_rng(seed)
        self.actor = Actor(self.sd, self.ad, hidden)
        self.c1 = Critic(self.sd, self.ad, hidden); self.c2 = Critic(self.sd, self.ad, hidden)
        with torch.no_grad():
            last = self.actor.net[6]; last.weight.mul_(0.0); last.bias.mul_(0.0)
        self.actor_t = copy.deepcopy(self.actor); self.c1_t = copy.deepcopy(self.c1); self.c2_t = copy.deepcopy(self.c2)
        self.aopt = torch.optim.Adam(self.actor.parameters(), lr)
        self.copt = torch.optim.Adam(list(self.c1.parameters()) + list(self.c2.parameters()), lr)
        self.buf = Buffer(self.sd, self.ad, buffer)
        self.gamma, self.polyak, self.batch = gamma, polyak, batch
        self.expl, self.policy_noise, self.noise_clip = expl, policy_noise, noise_clip
        self.d_base, self.d_extra, self.eta_thr, self.beta_eta, self.delay_rule = d_base, d_extra, eta_thr, beta_eta, delay_rule
        self.w0, self.kappa_d, self.h_slope, self.delta_res, self.u_reg, self.ridge = w0, kappa_d, h_slope, delta_res, u_reg, ridge
        self.losses = []; self.since_actor = 0; self.psi_now = 0.0; self.delay_log = []; self.episode = 0
        self.stored = None; self.last_w = 0.0

    # ---- prior and trust
    def prior_action(self, zs, q_set, qlim):
        return sensitivity_action(self.grid, zs[0], q_set, qlim, self.ridge)

    def trust(self, err_norm, sev):
        g = min(1.0, err_norm / V_LIM)
        return self.w0 * math.exp(-self.kappa_d * self.episode) * g * (1.0 + self.h_slope * sev)

    def act(self, s, zs, severity, explore=True, a_ls=None):
        with torch.no_grad(): u = self.actor(torch.from_numpy(s)[None]).numpy()[0]
        if explore: u = u + self.rng.normal(0, self.expl, self.ad)
        u = np.clip(u, -1, 1)
        w = self.trust(float(np.linalg.norm(V_REF - zs[0][self.grid.monitored])), severity)
        self.last_w = w
        if a_ls is None: a_ls = np.zeros(self.ad)
        self.stored = u
        return np.clip(a_ls + (1.0 - w) * self.delta_res * u, -1, 1)

    # ---- adaptive delay
    def _delay(self):
        loss = self.losses[-11:]
        if len(loss) < 3: return self.d_base
        eta = float(np.mean([abs((loss[k] - loss[k - 1]) / (loss[k - 1] + 1e-8)) for k in range(1, len(loss))]))
        sig = 1.0 / (1.0 + math.exp(-self.beta_eta * (eta - self.eta_thr)))
        raw = self.d_extra * sig * self.psi_now
        if self.delay_rule == "stoch": return self.d_base + raw
        return self.d_base + (int(math.floor(raw)) if self.delay_rule == "floor" else int(round(raw)))

    def update(self):
        if self.buf.n < self.batch: return
        s, a, r, s2 = self.buf.sample(self.batch, self.rng)
        with torch.no_grad():
            n = (torch.randn_like(a) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            a2 = (self.actor_t(s2) + n).clamp(-1, 1)
            y = r + self.gamma * torch.min(self.c1_t(s2, a2), self.c2_t(s2, a2))
        loss = F.mse_loss(self.c1(s, a), y) + F.mse_loss(self.c2(s, a), y)
        self.copt.zero_grad(); loss.backward(); self.copt.step()
        self.losses.append(float(loss)); self.since_actor += 1
        d = self._delay(); self.delay_log.append(d)
        fire = (self.rng.random() < 1.0 / d) if self.delay_rule == "stoch" else (self.since_actor >= d)
        if fire:
            self.since_actor = 0
            u_ = self.actor(s); q_ = self.c1(s, u_)
            aloss = -q_.mean() / q_.abs().mean().detach() + self.u_reg * (u_ ** 2).mean()
            self.aopt.zero_grad(); aloss.backward(); self.aopt.step()
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.c1, self.c1_t), (self.c2, self.c2_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()): pt.mul_(1 - self.polyak).add_(self.polyak * p)

    # ---- flat parameter access (federation)
    def nets(self): return [self.actor, self.c1, self.c2]

    def get_flat(self): return torch.cat([p.data.view(-1) for n in self.nets() for p in n.parameters()])

    def set_flat(self, v):
        i = 0
        for n in self.nets():
            for p in n.parameters(): k = p.numel(); p.data.copy_(v[i:i + k].view_as(p)); i += k
        self.actor_t.load_state_dict(self.actor.state_dict()); self.c1_t.load_state_dict(self.c1.state_dict())
        self.c2_t.load_state_dict(self.c2.state_dict())

    def n_params(self): return int(self.get_flat().numel())


# ======================================================================================
# Federation
# ======================================================================================
def dp_epsilon(sigma, rounds, delta=1e-5):
    """(eps, delta)-DP of ``rounds`` compositions of the Gaussian mechanism with noise multiplier ``sigma`` through
    zero-concentrated DP: rho = rounds / (2 sigma^2), eps = rho + 2 sqrt(rho ln(1/delta)).  Full participation,
    no subsampling amplification; for the data-dependent top-k mask the selection of indices is not covered."""
    if sigma <= 0: return float("inf")
    rho = rounds / (2 * sigma ** 2)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


class Federation:
    """phi <- phi + beta_m * sum_k p_k * Delta_k  with sparsified client updates Delta_k.

    rho        fraction of coordinates transmitted (1.0 = dense)
    mask       'topk' (largest-magnitude coordinates, indices are sent) or 'random' (public random coordinates)
    share      'all' (actor and critics) or 'actor' (only the actor is exchanged)
    dp_sigma   noise multiplier of the Gaussian mechanism (0 = off); updates are clipped to ``clip`` first
    """

    def __init__(self, agents, beta_m=0.9, rho=0.1, dp_sigma=0.0, clip=1.0, weights=None, rng=None, share="all", mask="topk"):
        self.agents, self.beta_m, self.rho, self.dp_sigma, self.clip = agents, beta_m, rho, dp_sigma, clip
        self.share, self.mask = share, mask
        k = len(agents); self.p = np.ones(k) / k if weights is None else np.array(weights) / np.sum(weights)
        self.g = agents[0].get_flat().clone()
        for a in agents: a.set_flat(self.g)
        self.n_actor = int(sum(p.numel() for p in agents[0].actor.parameters()))
        self.dim = self.n_actor if share == "actor" else len(self.g)
        self.rounds = 0; self.rng = rng or np.random.default_rng(0); self.bytes_up = []

    def round(self):
        dim = self.dim; upd = torch.zeros(dim)
        pub = self.rng.choice(dim, size=max(1, int(self.rho * dim)), replace=False) if (self.mask == "random" and self.rho < 1.0) else None
        for k, a in enumerate(self.agents):
            d = (a.get_flat() - self.g)[:dim]
            if self.dp_sigma > 0:
                d = d / max(1.0, float(d.norm()) / self.clip)
            if self.rho < 1.0:
                kk = max(1, int(self.rho * dim))
                idx = torch.from_numpy(pub) if pub is not None else torch.topk(d.abs(), kk).indices
                sp = torch.zeros(dim); sp[idx] = d[idx]
                if self.dp_sigma > 0: sp[idx] += torch.randn(kk) * self.dp_sigma * self.clip
                d = sp; self.bytes_up.append(kk * (4 if pub is not None else 8))
            else:
                if self.dp_sigma > 0: d = d + torch.randn(dim) * self.dp_sigma * self.clip
                self.bytes_up.append(dim * 4)
            upd += self.p[k] * d
        self.g[:dim] = self.g[:dim] + self.beta_m * upd
        for a in self.agents:
            if self.share == "actor":
                i = 0
                for p_ in a.actor.parameters(): n_ = p_.numel(); p_.data.copy_(self.g[i:i + n_].view_as(p_)); i += n_
                a.actor_t.load_state_dict(a.actor.state_dict())
            else:
                a.set_flat(self.g)
        self.rounds += 1

    def epsilon(self, delta=1e-5):
        return dp_epsilon(self.dp_sigma, self.rounds, delta) if self.dp_sigma > 0 else float("inf")

    def kb_per_round_per_node(self):
        return float(np.mean(self.bytes_up)) / 1024 if self.bytes_up else 0.0


# ======================================================================================
# Controller (sanitiser + prior + agent) and episode loop
# ======================================================================================
class Controller:
    """Per-episode control state: measurement -> sanitised record -> state vector -> action.
    With ``agent=None`` the action is the sensitivity prior alone."""

    def __init__(self, grid, sanitiser, agent=None, ridge=1e-3):
        self.grid, self.san, self.agent, self.ridge = grid, sanitiser, agent, ridge

    def _refresh(self, zs, q_set, qlim):
        a_ls = (self.agent.prior_action(zs, q_set, qlim) if self.agent is not None
                else sensitivity_action(self.grid, zs[0], q_set, qlim, self.ridge))
        self.zs, self.a_ls = zs, a_ls
        self.s = np.concatenate([self.san.state_vec(zs), a_ls]).astype(np.float32)

    def start(self, obs, q_set, qlim, sensor_mask=None):
        self.san.reset(obs, sensor_mask)
        self._refresh(self.san.observe(obs), q_set, qlim)

    def advance(self, obs, q_set, qlim):
        self._refresh(self.san.observe(obs), q_set, qlim)

    def act(self, explore=False):
        if self.agent is None: return self.a_ls
        return self.agent.act(self.s, self.zs, self.san.sev_eff, explore, self.a_ls)


def run_episode(grid, plant, ctrl, seed, learner=None, explore=False, reward=None, reset_kw=None):
    """One episode.  With ``learner`` (an FPTD4Agent) the transitions are stored and the agent is updated."""
    reward = reward or RewardConfig()
    obs = plant.reset(seed, **(reset_kw or {}))
    ctrl.start(obs, plant.q_set, plant.qlim, getattr(plant, "sensor_mask", None))
    a_prev = np.zeros(grid.m); e_prev = float(np.linalg.norm(V_REF - plant.v_true[grid.monitored]))
    ok, viol, vd, ret = [], [], [], 0.0
    for _ in range(plant.T):
        a = ctrl.act(explore)
        s = ctrl.s
        obs, info = plant.step(a)
        if info["diverged"]:
            rem = plant.T - len(ok); ok += [False] * rem; viol += [1.0] * rem; vd += [0.1] * rem
            break
        ctrl.advance(obs, plant.q_set, plant.qlim)
        san = ctrl.san
        terms = reward_terms(grid, info["v_true"], a, a_prev, e_prev, san.kappa, san.cat, reward, sev=san.sev_eff)
        r = total_reward(terms)
        if learner is not None:
            learner.psi_now = float(san.sev_eff)
            learner.buf.push(s, learner.stored, r, ctrl.s)
            learner.update()
        vt = info["v_true"][grid.monitored]; bad = np.abs(vt - V_REF) > V_LIM
        ok.append(not bad.any()); viol.append(bad.mean()); vd.append(np.abs(vt - V_REF).mean())
        ret += r; a_prev, e_prev = a, terms["en"]
    return dict(ok=ok, viol=viol, vd=vd, ret=ret)


def episode_scores(o, settle=1):
    ok = np.array(o["ok"][settle:])
    return dict(success=float(ok.mean() >= 0.9), VR=100 * float(np.mean(o["viol"][settle:])), VD=float(np.mean(o["vd"][settle:])))


# ======================================================================================
# Model
# ======================================================================================
class FPTD4:
    """Detector + sanitiser + federated residual TD3 agent for one grid.

    model = FPTD4(grid)                              # new detector with tau = 0.9
    model.fit_detector(vw, rw, y, val=(vw2, rw2, y2))
    model.calibrate(plant, seeds)                    # choose the flag threshold by closed-loop voltage deviation
    model.fit_controller([plant_1, plant_2, plant_3])
    model.reset(obs, plant.q_set, plant.qlim); a = model.act(); ...; model.observe(obs, q_set, qlim)
    """

    def __init__(self, grid, detector=None, delta1=0.8, ridge=1e-3, **agent_kw):
        self.grid = grid; self.detector = detector or TFVDetector()
        self.delta1, self.ridge, self.agent_kw = delta1, ridge, dict(agent_kw, ridge=ridge)
        self.agent = None; self.federation = None; self.controller = None

    # ---- detector
    def fit_detector(self, vw, rw, y, val=None, **kw):
        self.detector.fit(vw, rw, y, val, **kw); return self

    def score_windows(self, vw, rw):
        """Attack-category probabilities (B, 5) for windows of shape (B, NWIN)."""
        return self.detector.predict_proba(vw, rw)

    def calibrate(self, plant, seeds, taus=(0.3, 0.5, 0.7, 0.9, 0.97), tol=0.05, reset_kw=None):
        """Choose the detector flag threshold on validation scenarios.  For each candidate the sensitivity prior is run
        in closed loop behind the front-end and its mean voltage deviation is recorded; the smallest threshold (most
        sensitive detection) whose deviation is within ``tol`` (relative) of the best one is kept."""
        old = self.detector.tau; vds = {}
        for tau in taus:
            self.detector.tau = tau
            ctrl = Controller(self.grid, Sanitiser(self.detector, self.delta1), None, self.ridge)
            vds[tau] = float(np.mean([episode_scores(run_episode(self.grid, plant, ctrl, s, reset_kw=reset_kw))["VD"] for s in seeds]))
        best = min(vds.values())
        self.detector.tau = min(t for t in taus if vds[t] <= (1 + tol) * best)
        return dict(tau=self.detector.tau, vd=vds)

    # ---- controller
    def fit_controller(self, plants, n_episodes=200, seed=0, round_every=10, reset_kws=None, scenario_base=None,
                       reward=None, beta_m=0.9, rho=0.1, dp_sigma=0.0, clip=1.0, share="all", mask="topk"):
        """Federated training: one agent per plant (client).  Client k runs episode e on the scenario seed
        ``scenario_base + 1000 * k + e`` and the clients are aggregated every ``round_every`` episodes
        (a single plant trains one agent without federation)."""
        K = len(plants); reset_kws = reset_kws or [{} for _ in plants]
        base = 300000 + seed * 10000 if scenario_base is None else scenario_base
        agents = [FPTD4Agent(self.grid, seed * 100 + k, **self.agent_kw) for k in range(K)]
        ctrls = [Controller(self.grid, Sanitiser(self.detector, self.delta1), agents[k], self.ridge) for k in range(K)]
        fed = (Federation(agents, beta_m, rho, dp_sigma, clip, rng=np.random.default_rng(seed), share=share, mask=mask)
               if K > 1 else None)
        for ep in range(n_episodes):
            for k in range(K):
                agents[k].episode = ep
                run_episode(self.grid, plants[k], ctrls[k], base + 1000 * k + ep, learner=agents[k], explore=True, reward=reward,
                            reset_kw=reset_kws[k])
            if fed is not None and (ep + 1) % round_every == 0: fed.round()
        self.agent, self.federation = agents[0], fed
        self.controller = Controller(self.grid, Sanitiser(self.detector, self.delta1), self.agent, self.ridge)
        return self

    # ---- deployment
    def _ctrl(self):
        if self.controller is None:
            self.controller = Controller(self.grid, Sanitiser(self.detector, self.delta1), self.agent, self.ridge)
        return self.controller

    def reset(self, obs, q_set, qlim, sensor_mask=None):
        self._ctrl().start(obs, q_set, qlim, sensor_mask)

    def act(self):
        """Action in [-1, 1]^m for the current state (fraction of the instantaneous reactive capability)."""
        return self._ctrl().act(False)

    def observe(self, obs, q_set, qlim):
        self._ctrl().advance(obs, q_set, qlim)

    def evaluate(self, plant, seeds, reset_kw=None):
        """Closed-loop scores on held-out scenarios: per-episode success, violation rate [%] and mean voltage deviation [p.u.]."""
        rows = [episode_scores(run_episode(self.grid, plant, self._ctrl(), s, reset_kw=reset_kw)) for s in seeds]
        out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        out["SR"] = 100 * float(out["success"].mean()); out["mean_VD"] = float(out["VD"].mean())
        return out

    # ---- persistence
    def save(self, path):
        torch.save(dict(detector=self.detector.state_dict(), tau=self.detector.tau, actor=self.agent.actor.state_dict(),
                        episode=self.agent.episode), path)

    def load(self, path):
        ck = torch.load(path)
        self.detector.load_state_dict(ck["detector"]); self.detector.tau = ck["tau"]
        if self.agent is None: self.agent = FPTD4Agent(self.grid, **self.agent_kw)
        self.agent.actor.load_state_dict(ck["actor"]); self.agent.episode = ck["episode"]; self.controller = None
        return self
