> **Paper under revision.** The earlier paper is being replaced by a new study, which is in preparation. The text below describes the earlier version. The earlier paper is kept in the [archive-old-version](https://github.com/kingsleynwoke/h2-corridor-fleet-rl/tree/archive-old-version) branch.

# Spatially Correlated Hierarchical Bayesian Digital Twin & Fleet Optimization for National Hydrogen Transmission Corridors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/h2-corridor-fleet-rl/blob/main/notebooks/colab_runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Scalable fleet-level digital twin, **Unbiased Joseph-Form Hierarchical Spatial-Batch Bayesian updating**, **Restless-Bandit Spatial-VoI Whittle-Index POMDP**, and **PyTorch Primal-Dual Clipped PPO Actor-Critic (with GAE)** benchmark for 500-km to 2,500-km national hydrogen transmission corridors (*Wasserstoff-Kernnetz* scale).

## Key Verified Results (200 Unseen Paired 500-km Corridors = 600,000 Segment-Years / Policy)

| Fleet Integrity Policy | 30-Yr NPV [€M] | vs. Periodic 5-Yr | Mean / Peak-5Yr Ruptures (/10³) | Pigs / Digs | Final Frailty RMSE |
|---|---:|---:|---:|---:|---:|
| Periodic 5-Yr TSO (2z/yr) | €154.7 ± 14.0M | Baseline | 3.23 / 9.53 | 60.0 / 30.1 | 0.566 |
| Periodic 3.3-Yr TSO (3z/yr) | €148.0 ± 13.1M | −4.3% | 2.91 / 8.52 | 90.0 / 30.2 | 0.543 |
| Myopic Greedy RBI | €184.2 ± 15.6M | +19.1% | 4.25 / 12.49 | 42.7 / 18.8 | 0.587 |
| Matched Diagonal Whittle | €143.3 ± 13.5M | −7.3% | 2.97 / 8.80 | 65.4 / 22.8 | 0.554 |
| Primal-Dual PPO (PyTorch) | €120.5 ± 7.0M | −22.1% | 1.85 / 6.08 | 11.2 / 150.0 | 0.633 |
| **Spatial-VoI Whittle (Proposed)** | **€99.6 ± 9.9M** | **−35.6%** | **1.66 / 5.76** | **76.3 / 31.6** | **0.417** |

- **Unconfounded Value of Spatial Information (Spatial VoI):** Compared against a strictly matched **Diagonal Whittle** ablation (identical 3-year log-normal Whittle dig index and local VoI formula, diagonal $\boldsymbol{\Sigma}_\eta$), cross-zone Joseph-form Schur updating cuts 30-year corridor cost by **30.5%** (`44.1%` fewer ruptures, **34.9%** frailty RMSE drop below the `0.641` prior), exhibiting an exact **0.0% gap at $\rho_{\rm batch}=0$** and scaling monotonically to **35.9% cost savings** (`52.3%` fewer ruptures, `40.1%` lower RMSE) at $\rho_{\rm batch}=0.85$.
- **Diagnostic Whittle vs. Preventive Primal-Dual PPO:** Beats 90-pig 3.3-year Periodic TSO by **32.7%** using **15.2% fewer pigs**, and beats GAE-equipped PyTorch **Primal-Dual Clipped PPO** by **17.4%** using **4.7× fewer physical excavations** (`31.6` vs. `150.0` digs) — expanding to a **46.8% cost advantage over PPO** under a severe **60% excavation crew crunch** (`2 digs/yr`) via automatic overflow zone derating.
- **Economic Robustness & Millisecond National Scaling:** Wins across all mobilization-cost ($C_{\rm mob} \in [0.8, 5.0]$) and $0\%$–$5\%$ NPV discount regimes (**24.5%–31.9%** savings) while deciding across a 500-km corridor (`N = 100`) in **1.20 ms/yr** and a **2,500-km national network (`N = 500`, 50 pigging zones)** in **6.13 ms/yr** (Joseph-form Schur update: `0.33 ms`).

## Quick Start
```bash
pip install -r requirements.txt
python run_pipeline.py   # Runs 8/8 unit tests -> 6 corridor studies -> 6 SciencePlots figures (600 DPI)
```
