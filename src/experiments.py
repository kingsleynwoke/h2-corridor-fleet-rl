"""Full Reviewer-2-Hardened Reproducible Experimental Suite for Paper 08:
Corridor-Scale Hydrogen Pipeline Network Digital Twin & Multi-Asset Fleet Optimization
(Hierarchical Spatial-VoI Whittle-Index POMDP vs. Matched Diagonal Whittle vs. Primal-Dual PPO).

Runs 6 strictly out-of-sample paired Common Random Numbers (CRN) studies:
  Study 1: Main 6-Policy Benchmark on 200 unseen 500-km corridors (600,000 seg-yr/policy)
           - Periodic 5-Yr TSO (2 zones/yr = 60 pigs)
           - Periodic 3.3-Yr TSO (3 zones/yr = 90 pigs — equal-budget periodic baseline!)
           - Myopic Greedy RBI
           - Matched Diagonal Whittle POMDP (identical Whittle/VoI equations, diagonal Sigma_eta!)
           - Primal-Dual PPO Actor-Critic (competitive PyTorch GAE + value-critic Deep RL!)
           - Spatial-VoI Whittle POMDP (Proposed — full cross-zone Schur coupling!)
  Study 2: Unconfounded Spatial & Steel-Batch Correlation Sweep (rho_batch in {0.0, 0.30, 0.65, 0.85},
           with exact zero-correlation limit at rho_batch = 0.0!)
  Study 3: Operational Resilience Stress Tests (Crew Crunch, H2 Ramp-Up, High Noise & False Calls)
  Study 4: Computational Scalability Audit (N = 20 -> 500 segments, up to 2,500 km network)
  Study 5: Economic Sensitivity Sweep (Mobilization cost C_mob & NPV discount rate 0%, 3%, 5%)
  Study 6: Single-Corridor 30-Year Spatio-Temporal Frailty Learning & Intervention Trace
"""
from __future__ import annotations
import json
import os
import time
import torch  # Load torch first on Windows
import numpy as np
import pandas as pd

from src.corridor_env import (
    CorridorConfig,
    HierarchicalCorridorTwin,
    annual_crack_increment,
    build_corridor_topology,
    pod_probability,
    sample_corridor_instance,
    simulate_corridor_episode,
)
from src.policies import (
    make_myopic_greedy_rbi_policy,
    make_periodic_tso_policy,
    make_rl_policy,
    make_spatial_whittle_pomdp_policy,
    train_constrained_rl_agent,
)

ROOT = os.path.dirname(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")


def _eval_policy_paired(
    cfg: CorridorConfig,
    topo: dict,
    policy_fn,
    seeds: list[int],
    use_spatial_twin: bool = True,
) -> dict:
    outs = [simulate_corridor_episode(cfg, topo, policy_fn, seed=s, use_spatial_twin=use_spatial_twin) for s in seeds]
    costs = np.array([o["total_cost_npv"] for o in outs])
    fails = np.array([o["n_failures"] for o in outs])
    return {
        "mean_cost_npv": float(np.mean(costs)),
        "se_cost_npv": float(np.std(costs, ddof=1) / np.sqrt(len(costs))),
        "ci95_cost_npv": float(1.96 * np.std(costs, ddof=1) / np.sqrt(len(costs))),
        "p95_cost_npv": float(np.percentile(costs, 95)),
        "cost_pig": float(np.mean([o["cost_pig"] for o in outs])),
        "cost_dig": float(np.mean([o["cost_dig"] for o in outs])),
        "cost_derate": float(np.mean([o["cost_derate"] for o in outs])),
        "cost_fail": float(np.mean([o["cost_fail"] for o in outs])),
        "mean_failures": float(np.mean(fails)),
        "annual_fail_per_1000seg": float(np.mean([o["annual_fail_rate"] for o in outs]) * 1000.0),
        "peak_roll5_fail_per_1000seg": float(np.mean([o["peak_roll5_fail_per_1000seg"] for o in outs])),
        "p_zero_rupture": float(np.mean(fails == 0)),
        "mean_pigs": float(np.mean([o["n_pigs"] for o in outs])),
        "mean_digs": float(np.mean([o["n_digs"] for o in outs])),
        "mean_derates": float(np.mean([o["n_derates"] for o in outs])),
        "init_eta_rmse": float(np.mean([o["init_eta_rmse"] for o in outs])),
        "final_eta_rmse": float(np.mean([o["final_eta_rmse"] for o in outs])),
        "annual_fail_curve": np.mean([o["annual_fail_hist"] for o in outs], axis=0),
        "eta_rmse_curve": np.mean([o["eta_rmse_hist"] for o in outs], axis=0),
    }


def tune_whittle_and_diagonal_on_val(cfg: CorridorConfig, topo: dict) -> tuple[dict, dict]:
    """Tune (w_dig_thresh, voi_pig_thresh) independently for Spatial-VoI Whittle and Matched
    Diagonal Whittle over the EXACT SAME 3x3 grid on 25 disjoint validation corridors."""
    val_seeds = list(range(5000, 5025))
    grid_wd = (0.12, 0.25, 0.45, 0.75)
    grid_vp = (2.0, 3.5, 5.5)

    best_sp, best_dg = None, None
    for wd in grid_wd:
        for vp in grid_vp:
            pol = make_spatial_whittle_pomdp_policy(w_dig_thresh=wd, voi_pig_thresh=vp)
            r_sp = _eval_policy_paired(cfg, topo, pol, val_seeds, use_spatial_twin=True)
            sc_sp = r_sp["mean_cost_npv"] + 200.0 * max(0.0, r_sp["annual_fail_per_1000seg"] - 1.0)
            if best_sp is None or sc_sp < best_sp["score"]:
                best_sp = {"score": sc_sp, "w_dig": wd, "voi_pig": vp, "val_cost": r_sp["mean_cost_npv"]}

            r_dg = _eval_policy_paired(cfg, topo, pol, val_seeds, use_spatial_twin=False)
            sc_dg = r_dg["mean_cost_npv"] + 200.0 * max(0.0, r_dg["annual_fail_per_1000seg"] - 1.0)
            if best_dg is None or sc_dg < best_dg["score"]:
                best_dg = {"score": sc_dg, "w_dig": wd, "voi_pig": vp, "val_cost": r_dg["mean_cost_npv"]}

    return best_sp, best_dg


def run_single_corridor_trace(cfg: CorridorConfig, topo: dict, policy_fn, seed: int = 10012) -> dict:
    """Record full 30-year 100-segment spatio-temporal arrays for Fig. 3 visualization."""
    rng_init = np.random.default_rng(seed)
    rng_obs = np.random.default_rng(seed + 100_000)
    state = sample_corridor_instance(cfg, topo, rng_init)
    twin = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=True)
    T, N, Z = cfg.horizon_yr, cfg.n_segments, cfg.n_zones

    a_true_hist = np.zeros((T, N), dtype=np.float32)
    mu_a_hist = np.zeros((T, N), dtype=np.float32)
    mu_eta_hist = np.zeros((T, N), dtype=np.float32)
    std_eta_hist = np.zeros((T, N), dtype=np.float32)
    pig_map = np.zeros((T, Z), dtype=np.float32)
    dig_map = np.zeros((T, N), dtype=np.float32)

    for yr in range(T):
        pig_zones, dig_segs, derate_zones = policy_fn(twin, state["stress_mult"], yr, cfg, topo)
        pig_zones = list(dict.fromkeys(int(z) for z in pig_zones))[: cfg.max_zones_pig_yr]
        dig_segs = list(dict.fromkeys(int(s) for s in dig_segs))[: cfg.max_digs_yr]

        for z in pig_zones:
            pig_map[yr, z] = 1.0
            z_segs = np.where(topo["zone_of"] == z)[0]
            pods = pod_probability(state["a"][z_segs], cfg)
            real_det = rng_obs.random(len(z_segs)) < pods
            det = real_det | (rng_obs.random(len(z_segs)) < cfg.false_call_rate)
            meas = np.where(real_det, np.maximum(0.3, state["a"][z_segs] + rng_obs.normal(0.0, cfg.sigma_size_mm, size=len(z_segs))), rng_obs.uniform(1.5, 3.2, size=len(z_segs)))
            twin.update_from_zone_inspection(z_segs, det, meas, state["stress_mult"], yr)

        if len(dig_segs) > 0:
            dig_arr = np.asarray(dig_segs, dtype=np.int32)
            dig_map[yr, dig_arr] = 1.0
            state["a"][dig_arr] = 0.50
            twin.apply_repair(dig_arr, year=yr)

        der_mask = np.isin(topo["zone_of"], derate_zones) if len(derate_zones) > 0 else np.zeros(N, dtype=bool)
        a_true_hist[yr] = state["a"]
        mu_a_hist[yr] = twin.mu_a
        mu_eta_hist[yr] = twin.mu_eta
        std_eta_hist[yr] = np.sqrt(np.maximum(np.diag(twin.Cov_eta), 1e-6))

        state["a"] += annual_crack_increment(state["a"], state["eta"], state["stress_mult"], der_mask, yr, cfg)
        fails = state["a"] >= cfg.a_crit_mm
        if np.any(fails):
            fi = np.where(fails)[0]
            state["a"][fi] = 0.50
            twin.apply_repair(fi, year=yr)
        twin.predict_one_year(state["stress_mult"], der_mask, yr)

    return {
        "eta_true": state["eta"].astype(np.float32),
        "x_km": topo["x_km"].astype(np.float32),
        "zone_of": topo["zone_of"].astype(np.int32),
        "batch_of": topo["batch_of"].astype(np.int32),
        "a_true_hist": a_true_hist,
        "mu_a_hist": mu_a_hist,
        "mu_eta_hist": mu_eta_hist,
        "std_eta_hist": std_eta_hist,
        "pig_map": pig_map,
        "dig_map": dig_map,
    }


def run_all_studies() -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.set_num_threads(4)
    t_start = time.perf_counter()

    cfg = CorridorConfig()
    topo = build_corridor_topology(cfg, seed=2026)

    print("1. Tuning Spatial-VoI Whittle & Matched Diagonal Whittle on 25 validation corridors...", flush=True)
    best_sp, best_dg = tune_whittle_and_diagonal_on_val(cfg, topo)
    print(f"   Val-tuned Spatial Whittle : w_dig={best_sp['w_dig']}, voi_pig={best_sp['voi_pig']} (val={best_sp['val_cost']:.1f})", flush=True)
    print(f"   Val-tuned Diagonal Whittle: w_dig={best_dg['w_dig']}, voi_pig={best_dg['voi_pig']} (val={best_dg['val_cost']:.1f})", flush=True)

    print("2. Training PyTorch Primal-Dual Clipped PPO Actor-Critic (160 episodes + GAE Critic)...", flush=True)
    t_rl = time.perf_counter()
    rl_agent, rl_hist = train_constrained_rl_agent(cfg, topo, n_episodes=160, lr=1.8e-3, target_annual_fail_per_1000=0.95, seed=2026)
    pd.DataFrame(rl_hist).to_csv(os.path.join(RESULTS_DIR, "rl_training_history.csv"), index=False)
    print(f"   Trained Primal-Dual PPO Actor-Critic in {time.perf_counter()-t_rl:.1f}s", flush=True)

    val_seeds = list(range(5000, 5025))
    best_rl_th = (0.50, 0.50)
    best_rl_sc = 1e9
    for st in (0.48, 0.60, 0.72, 0.82):
        for zt in (0.35, 0.48, 0.62):
            rv = _eval_policy_paired(cfg, topo, make_rl_policy(rl_agent, st, zt), val_seeds, use_spatial_twin=True)
            sc = rv["mean_cost_npv"] + 200.0 * max(0.0, rv["annual_fail_per_1000seg"] - 1.0)
            if sc < best_rl_sc:
                best_rl_sc = sc
                best_rl_th = (st, zt)
    print(f"   Val-tuned PPO thresholds  : seg={best_rl_th[0]}, zone={best_rl_th[1]} (val={best_rl_sc:.1f})", flush=True)

    policies = [
        ("Periodic 5-Yr TSO (2z/yr)", make_periodic_tso_policy(4.5, zones_per_yr=2), False),
        ("Periodic 3.3-Yr TSO (3z/yr)", make_periodic_tso_policy(4.5, zones_per_yr=3), False),
        ("Myopic Greedy RBI", make_myopic_greedy_rbi_policy(0.012, 0.010), False),
        ("Matched Diagonal Whittle", make_spatial_whittle_pomdp_policy(best_dg["w_dig"], best_dg["voi_pig"]), False),
        ("Primal-Dual PPO (PyTorch)", make_rl_policy(rl_agent, *best_rl_th), True),
        ("Spatial-VoI Whittle (Proposed)", make_spatial_whittle_pomdp_policy(best_sp["w_dig"], best_sp["voi_pig"]), True),
    ]

    # --- Study 1: Main 200-Corridor Paired CRN Out-of-Sample Benchmark (600,000 seg-yr/policy) ---
    print("3. Running Study 1: 200 unseen paired 500-km corridors (600,000 seg-yr/policy)...", flush=True)
    test_seeds = list(range(10_000, 10_200))
    s1_rows = []
    eta_curves, fail_curves = {}, {}
    for name, pfn, use_sp in policies:
        r = _eval_policy_paired(cfg, topo, pfn, test_seeds, use_spatial_twin=use_sp)
        eta_curves[name] = r.pop("eta_rmse_curve")
        fail_curves[name] = r.pop("annual_fail_curve")
        s1_rows.append({"policy": name, **r})
    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(os.path.join(RESULTS_DIR, "study1_main_benchmark.csv"), index=False)
    np.savez_compressed(
        os.path.join(RESULTS_DIR, "study1_curves.npz"),
        **{f"eta_{k}": v for k, v in eta_curves.items()},
        **{f"fail_{k}": v for k, v in fail_curves.items()},
    )
    cols_show = ["policy", "mean_cost_npv", "ci95_cost_npv", "annual_fail_per_1000seg", "peak_roll5_fail_per_1000seg", "mean_pigs", "mean_digs", "final_eta_rmse"]
    print(df_s1[cols_show].to_string(index=False), flush=True)

    # --- Study 2: Unconfounded Spatial & Batch Correlation Sweep (rho_batch in {0.0, 0.30, 0.65, 0.85}) ---
    print("\n4. Running Study 2: Unconfounded Spatial-Batch Correlation Sweep (exact zero-corr at rho=0)...", flush=True)
    s2_seeds = list(range(20_000, 20_100))
    s2_rows = []
    # Use identical policy thresholds for Diagonal vs Spatial Whittle so ONLY the Schur covariance coupling differs!
    matched_wh = make_spatial_whittle_pomdp_policy(best_sp["w_dig"], best_sp["voi_pig"])
    for rho in (0.0, 0.30, 0.65, 0.85):
        c_rho = CorridorConfig(rho_batch=rho)
        t_rho = build_corridor_topology(c_rho, seed=2026, zero_spatial_when_rho0=True)
        for name, pfn, use_sp in [
            ("Periodic 5-Yr TSO (2z/yr)", make_periodic_tso_policy(4.5, zones_per_yr=2), False),
            ("Matched Diagonal Whittle", matched_wh, False),
            ("Primal-Dual PPO (PyTorch)", make_rl_policy(rl_agent, *best_rl_th), True),
            ("Spatial-VoI Whittle (Proposed)", matched_wh, True),
        ]:
            r = _eval_policy_paired(c_rho, t_rho, pfn, s2_seeds, use_spatial_twin=use_sp)
            s2_rows.append({
                "rho_batch": rho,
                "policy": name,
                "mean_cost_npv": r["mean_cost_npv"],
                "ci95_cost_npv": r["ci95_cost_npv"],
                "annual_fail_per_1000seg": r["annual_fail_per_1000seg"],
                "final_eta_rmse": r["final_eta_rmse"],
            })
    pd.DataFrame(s2_rows).to_csv(os.path.join(RESULTS_DIR, "study2_spatial_correlation_sweep.csv"), index=False)

    # --- Study 3: Operational Stress Tests ---
    print("5. Running Study 3: Operational Resilience Stress Tests...", flush=True)
    s3_seeds = list(range(30_000, 30_100))
    stress_cfgs = [
        ("Baseline (5 digs/yr, 100% H2)", CorridorConfig()),
        ("Crew Crunch (2 digs/yr)", CorridorConfig(max_digs_yr=2, max_zones_pig_yr=2)),
        ("H2 Ramp-Up (20->100% Yr 10)", CorridorConfig(h2_ramp_year=10)),
        ("High Noise & False Calls", CorridorConfig(false_call_rate=0.20, sigma_size_mm=0.80)),
    ]
    s3_rows = []
    for sc_name, c_sc in stress_cfgs:
        t_sc = build_corridor_topology(c_sc, seed=2026)
        for name, pfn, use_sp in [
            ("Periodic 5-Yr TSO (2z/yr)", make_periodic_tso_policy(4.5, zones_per_yr=2), False),
            ("Periodic 3.3-Yr TSO (3z/yr)", make_periodic_tso_policy(4.5, zones_per_yr=3), False),
            ("Matched Diagonal Whittle", make_spatial_whittle_pomdp_policy(best_dg["w_dig"], best_dg["voi_pig"]), False),
            ("Primal-Dual PPO (PyTorch)", make_rl_policy(rl_agent, *best_rl_th), True),
            ("Spatial-VoI Whittle (Proposed)", make_spatial_whittle_pomdp_policy(best_sp["w_dig"], best_sp["voi_pig"]), True),
        ]:
            r = _eval_policy_paired(c_sc, t_sc, pfn, s3_seeds, use_spatial_twin=use_sp)
            s3_rows.append({
                "scenario": sc_name,
                "policy": name,
                "mean_cost_npv": r["mean_cost_npv"],
                "annual_fail_per_1000seg": r["annual_fail_per_1000seg"],
                "peak_roll5_fail_per_1000seg": r["peak_roll5_fail_per_1000seg"],
                "mean_derates": r["mean_derates"],
            })
    pd.DataFrame(s3_rows).to_csv(os.path.join(RESULTS_DIR, "study3_stress_tests.csv"), index=False)

    # --- Study 4: Computational Scalability Audit (N = 20 -> 500 segments / 2,500 km) ---
    print("6. Running Study 4: Network Scalability Audit (N = 20 -> 500 segments)...", flush=True)
    s4_rows = []
    wh_pol = make_spatial_whittle_pomdp_policy(best_sp["w_dig"], best_sp["voi_pig"])
    rl_pol = make_rl_policy(rl_agent, *best_rl_th)
    for N_seg, N_z in [(20, 2), (50, 5), (100, 10), (250, 25), (500, 50)]:
        c_n = CorridorConfig(n_segments=N_seg, n_zones=N_z, n_batches=min(10, N_z), max_digs_yr=max(2, N_seg // 20), max_zones_pig_yr=max(1, N_z // 3))
        t_n = build_corridor_topology(c_n, seed=42)
        tw = HierarchicalCorridorTwin(c_n, t_n, use_spatial_coupling=True)
        sm = np.ones(N_seg)
        wh_pol(tw, sm, 5, c_n, t_n)
        t0 = time.perf_counter()
        for _ in range(20):
            wh_pol(tw, sm, 5, c_n, t_n)
        ms_wh = (time.perf_counter() - t0) * 1000.0 / 20.0

        rl_pol(tw, sm, 5, c_n, t_n)
        t0 = time.perf_counter()
        for _ in range(20):
            rl_pol(tw, sm, 5, c_n, t_n)
        ms_rl = (time.perf_counter() - t0) * 1000.0 / 20.0

        z0 = np.where(t_n["zone_of"] == 0)[0]
        t0 = time.perf_counter()
        for _ in range(20):
            tw.update_from_zone_inspection(z0, np.ones(len(z0), dtype=bool), np.full(len(z0), 2.5), sm, 5)
        ms_upd = (time.perf_counter() - t0) * 1000.0 / 20.0

        s4_rows.append({
            "n_segments": N_seg,
            "corridor_km": N_seg * 5,
            "whittle_decision_ms": ms_wh,
            "rl_decision_ms": ms_rl,
            "bayes_update_ms": ms_upd,
        })
    pd.DataFrame(s4_rows).to_csv(os.path.join(RESULTS_DIR, "study4_scalability.csv"), index=False)

    # --- Study 5 (NEW Minor 6): Mobilization Cost C_mob & NPV Discount Rate Sensitivity ---
    print("7. Running Study 5: Mobilization Cost C_mob & Discount Rate (0%, 3%, 5%) Sensitivity...", flush=True)
    s5_seeds = list(range(50_000, 50_080))
    econ_cfgs = [
        ("Low Mobilization (C_mob=0.8)", CorridorConfig(c_pig_mob=0.80)),
        ("High Mobilization (C_mob=5.0)", CorridorConfig(c_pig_mob=5.00)),
        ("Undiscounted (0% NPV)", CorridorConfig(discount_rate=0.00)),
        ("High Discount (5% NPV)", CorridorConfig(discount_rate=0.05)),
    ]
    s5_rows = []
    for ec_name, c_ec in econ_cfgs:
        t_ec = build_corridor_topology(c_ec, seed=2026)
        for name, pfn, use_sp in [
            ("Periodic 5-Yr TSO (2z/yr)", make_periodic_tso_policy(4.5, zones_per_yr=2), False),
            ("Matched Diagonal Whittle", make_spatial_whittle_pomdp_policy(best_dg["w_dig"], best_dg["voi_pig"]), False),
            ("Primal-Dual PPO (PyTorch)", make_rl_policy(rl_agent, *best_rl_th), True),
            ("Spatial-VoI Whittle (Proposed)", make_spatial_whittle_pomdp_policy(best_sp["w_dig"], best_sp["voi_pig"]), True),
        ]:
            r = _eval_policy_paired(c_ec, t_ec, pfn, s5_seeds, use_spatial_twin=use_sp)
            s5_rows.append({
                "regime": ec_name,
                "policy": name,
                "mean_cost_npv": r["mean_cost_npv"],
                "annual_fail_per_1000seg": r["annual_fail_per_1000seg"],
            })
    pd.DataFrame(s5_rows).to_csv(os.path.join(RESULTS_DIR, "study5_economic_sensitivity.csv"), index=False)

    # --- Study 6: Single-Corridor 30-Yr Spatio-Temporal Trace ---
    print("8. Recording single-corridor 30-year spatial learning trace...", flush=True)
    trace = run_single_corridor_trace(cfg, topo, wh_pol, seed=10012)
    np.savez_compressed(os.path.join(RESULTS_DIR, "study6_corridor_trace.npz"), **trace)

    summary = {
        "best_spatial_whittle": best_sp,
        "best_diagonal_whittle": best_dg,
        "best_rl_thresh": list(best_rl_th),
        "total_runtime_s": float(time.perf_counter() - t_start),
        "study1": s1_rows,
        "study4": s4_rows,
    }
    with open(os.path.join(RESULTS_DIR, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL 6 REVIEWER-2-HARDENED CORRIDOR STUDIES COMPLETE IN {time.perf_counter()-t_start:.1f}s!", flush=True)
    return summary


if __name__ == "__main__":
    run_all_studies()
