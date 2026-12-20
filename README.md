# Spatially Correlated Hierarchical Bayesian Digital Twin & Fleet Optimization for National Hydrogen Transmission Corridors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/h2-corridor-fleet-rl/blob/main/notebooks/colab_runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Scalable fleet-level digital twin, **Hierarchical Spatial-Batch Bayesian updating**, **Restless-Bandit Spatial-VoI Whittle-Index POMDP**, and **PyTorch Risk-Constrained Primal-Dual Deep RL** benchmark for 500-km to 2,500-km national hydrogen transmission corridors (*Wasserstoff-Kernnetz* scale).

## Key Verified Results (200 Unseen Paired 500-km Corridors = 600,000 Segment-Years / Policy)

| Fleet Integrity Policy | 30-Yr NPV [€M] | vs. Periodic TSO | Ruptures / 10³ seg-yr | Meets 1.0/10³ Cap? |
|---|---:|---:|---:|:---:|
| Periodic 5-Yr TSO | €103.9M | Baseline | 1.98 | No |
| Myopic Greedy RBI | €245.1M | +135.9% | 5.57 | No |
| Independent Asset POMDP | €141.9M | +36.7% | 2.92 | No |
| Constrained Deep RL (PyTorch) | €226.6M | +118.2% | 5.08 | No |
| **Spatial-VoI Whittle POMDP (Proposed)** | **€58.7M** | **−43.5%** | **0.80** | **Yes** |

- **Pure Value of Spatial Information (Spatial VoI):** Cuts 30-year corridor cost by **58.7%** and ruptures by **72.7%** vs. an identical Independent Asset POMDP lacking cross-zone Schur-complement steel-batch updating.
- **Operational Resilience:** Retains **25.3%–49.1%** cost savings vs. Periodic TSO across **60% crew crunches** (activating automatic overflow zone derating), **phased 20%→100% H₂ ramp-ups**, and **20% EMAT false-call noise**.
- **National Backbone Real-Time Speed:** Decides across a 500-km corridor (`N = 100`) in **1.05 ms/yr** and a **2,500-km national network (`N = 500`, 50 pigging zones)** in **6.43 ms/yr** (exact Schur-complement update: `2.40 ms`).

## Quick Start
```bash
pip install -r requirements.txt
python run_pipeline.py   # Runs 6/6 unit tests -> 5 corridor studies -> 6 SciencePlots figures (600 DPI)
```
