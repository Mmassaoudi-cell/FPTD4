# FPTD4

FPTD4 is a cyber-resilient federated physics-informed TD3 controller with an attack-aware adaptive policy delay for decentralised voltage control in distribution networks. `fptd4.py` is a single, self-contained implementation of the model:

- a time-frequency-visual detector that classifies false data injection attacks (normal, false demand, bus replacement, noise injection, data loss) from the S-transform of per-bus voltage and AC-residual windows;
- redirected control (normal-condition recovery, fake-attack defense, exchange-attack defense) that replaces or de-biases flagged measurements and passes the detector output to the controller;
- a TD3 agent whose actor learns a bounded residual on a least-squares sensitivity action, with a cyber-aware reward, an attack-severity-dependent trust in the prior and an adaptive policy-update delay;
- federated averaging with a damped server step, top-k or public-mask sparsification and optional differential-privacy noise.

The file contains the model only. The power system enters through a `Grid` (DER placement and voltage sensitivities) and a plant object with the small interface documented in the module.

## Install

Tested with Python 3.13. The only dependencies are `numpy`, `scipy` and `torch`:

```bash
pip install numpy scipy torch
```

## Usage

```python
from fptd4 import FPTD4, Grid

# der_bus: (m,) DER bus indices; monitored: (n,) boolean mask; gq: (n, m) dV/dQ in p.u./MVAr; s_rated in MVA
grid = Grid(der_bus=der_bus, monitored=monitored, gq=gq, s_rated=s_rated)
model = FPTD4(grid)

# fit and calibrate the detector (windows are (B, 32) arrays; labels 0 = normal, 1..4 = attack category)
model.fit_detector(vw, rw, y, val=(vw_val, rw_val, y_val))
model.calibrate(plant, validation_seeds)            # flag threshold chosen by closed-loop voltage deviation

# federated training: one plant per client, aggregation every 10 episodes
model.fit_controller([plant_a, plant_b, plant_c], n_episodes=200, seed=0)

# scoring
probabilities = model.score_windows(vw_new, rw_new)   # (B, 5) attack-category probabilities
metrics = model.evaluate(plant, test_seeds)            # success rate, violation rate, voltage deviation

# deployment, one control step at a time
model.reset(obs, plant.q_set, plant.qlim)
action = model.act()                                    # in [-1, 1]^m, fraction of the reactive capability
model.observe(next_obs, plant.q_set, plant.qlim)
```

## Headline result

On the IEEE 33-bus feeder under measurement-level false data injection (20 training seeds, 100 held-out scenarios), FPTD4 reaches a mean voltage deviation of 7.46 ± 0.07 × 10⁻³ p.u. and a success rate of 97.7 ± 0.6 %, against 11.88 ± 0.75 × 10⁻³ p.u. and 83.3 ± 5.9 % for TD3 (Holm-corrected p < 10⁻¹²), and it outperforms DDPG, SAC and PPO as well. A model-based sensitivity controller that uses the same network model reaches a comparable 7.2–7.5 × 10⁻³ p.u., so the gain over the learned baselines comes mainly from the physics prior.

## Citation

```bibtex
@article{massaoudi2026fptd4,
  title  = {FPTD4: A Cyber-Resilient Enhanced Federated Physics-Informed TD3 with Adaptive Delay for Decentralized Voltage Control},
  author = {Massaoudi, Mohamed and Ez Eddin, Maymouna},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

MIT. See `LICENSE`.

## Contact

Mohamed Massaoudi, mohamed.massaoudi@tamu.edu
