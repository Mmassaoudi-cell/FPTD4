# FPTD4: Cyber-Resilient Enhanced Federated Physics-Informed TD3 with Adaptive Delay

Reference implementation accompanying the paper *"FPTD4: Cyber-Resilient Enhanced Federated
Physics-Informed TD3 with Adaptive Delay for Decentralized Voltage Control"* (Massaoudi &
Ez Eddin). This repository is provided for reproducibility of the proposed method; it does not
include the manuscript, figures, or tables.

## What's here

`FPTD4_Simulation_Results.ipynb` is a self-contained notebook implementing the full proposed
framework end to end:

1. **IEEE bus system environments** (14-, 33-, 69-, 118-bus) built on `pandapower`, exposing a
   Gym-like `reset()`/`step()` interface for AC power-flow-based voltage control.
2. **Time-Frequency Visual (TFV) attack detector** — an S-Transform-based fingerprint extractor
   feeding a deep classifier that identifies false data injection attack (FDIA) categories
   (normal operation, false load, bus replacement, noise injection, data loss) in real time.
3. **Redirected control strategies** — Normal Condition Recovery (NCR), Fake Attack Defense
   (FAD), and Exchange Attack Defense (EAD) — that correct compromised control signals based on
   the detector's output.
4. **FPTD4 agent** — a Twin Delayed Deep Deterministic Policy Gradient (TD3) agent extended
   with physics-informed action correction (Q-V sensitivity-based blending), a multi-objective
   cyber-aware reward, and an attack-aware adaptive policy delay schedule.
5. **Federated learning** — momentum-enhanced federated averaging with sample-weighted
   aggregation, gradient compression, and differential-privacy noise injection for
   privacy-preserving multi-region training.
6. **Training and evaluation engine**, including the ablation study over individual FPTD4
   components and the sensitivity analysis of the adaptive policy delay under varying attack
   intensities.

Running the notebook top to bottom trains and evaluates the agents from scratch and reproduces
the experiments reported in the paper; no precomputed results, figures, or tables are checked
into this repository.

## Requirements

See `requirements.txt`. A CUDA-capable GPU is optional; the notebook falls back to CPU
execution automatically.

## Usage

```bash
pip install -r requirements.txt
jupyter notebook FPTD4_Simulation_Results.ipynb
```

Run the cells sequentially. Each experiment section is self-contained and can also be run
independently after the shared environment, detector, and agent definitions in the earlier
cells have been executed.
