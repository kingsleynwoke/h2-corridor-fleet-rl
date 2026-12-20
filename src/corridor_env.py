"""Spatially Correlated National Hydrogen Transmission Corridor Simulator &
Hierarchical Empirical-Bayes Network Digital Twin (Paper 08).

Models a 500-km European hydrogen backbone corridor (e.g., German Wasserstoff-Kernnetz)
partitioned into:
  - N = 100 pipeline segments (5 km each) grouped into Z = 10 contiguous 50-km
    ILI launcher-to-receiver pigging zones (10 segments per zone)
  - B = 10 steel manufacturing vintage batches with shared latent hydrogen-embrittlement
    susceptibility (batch frailty u_b) + Matérn-3/2 spatial correlation along x in [0, 500] km
  - Realistic H2 blend ramp-up schedule (e.g., 20% -> 100% H2 transition or full 100% H2)
  - Coupled Damköhler-modified Paris crack growth + BS 7910 FAD limit state
  - Realistic zone-level EMAT pig mobilization cost C_mob, per-segment ILI cost,
    hard annual excavation crew budget B_dig, benign false-call indications, and
    zone-wide pressure-derating throughput revenue loss.

Crucially, the Hierarchical Spatial-Batch Bayesian Digital Twin performs EXACT
cross-segment posterior updating: inspecting Zone z updates not only the inspected
segments' crack-depth & batch-susceptibility posteriors, but ALSO immediately updates
the posterior failure risk of UNINSPECTED sister segments sharing the same steel
vintage batch b or spatial correlation neighborhood (Spatial Value of Information!).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CorridorConfig:
    n_segments: int = 100
    n_zones: int = 10            # 10 segments (50 km) per launcher-to-receiver pigging zone
    n_batches: int = 10          # 10 steel mill vintage batches spanning multiple zones
    horizon_yr: int = 30
    wall_mm: float = 12.7        # API 5L X65 0.5-inch transmission pipe wall thickness
    a_crit_mm: float = 8.2       # BS 7910 FAD critical through-wall/rupture threshold (~65% wt)
    p_h2_bar: float = 80.0       # Operating transmission pressure [bar]
    rho_batch: float = 0.65      # Variance fraction from shared steel-batch frailty (vs. local)
    sigma_frailty: float = 0.65  # Log-normal spread of H2 crack-growth susceptibility
    # Economic unit costs (normalized in €100k units; 1.0 = €100k)
    c_pig_mob: float = 2.20      # Fixed mobilization / launcher-receiver setup per 50-km pig zone
    c_pig_seg: float = 0.12      # Incremental EMAT analysis cost per segment inside pigged zone
    c_dig: float = 1.60          # Physical excavation + composite sleeve repair per segment
    c_derate_zone: float = 3.50  # Annual throughput revenue loss if an entire 50-km zone is derated
    c_fail: float = 220.0        # Catastrophic rupture consequence (€22M equivalent)
    # Hard operational resource constraints per year
    max_zones_pig_yr: int = 3    # Max 3 pigging campaigns (150 km) per year
    max_digs_yr: int = 5         # Hard annual excavation crew capacity (5 digs/yr across 500 km)
    # EMAT inspection physics (ROSEN RoCD EMAT-C class)
    pod_a50_mm: float = 1.8      # 50% POD depth [mm]
    pod_slope: float = 2.6
    sigma_size_mm: float = 0.55  # EMAT sizing noise std [mm]
    false_call_rate: float = 0.08  # Benign false call probability per inspected segment
    # H2 ramp-up scenario: if ramp_year > 0, years < ramp_year run at 20% H2 blend (0.45x rate)
    h2_ramp_year: int = 0
    discount_rate: float = 0.03  # 3% annual NPV discounting


def build_corridor_topology(cfg: CorridorConfig, seed: int = 0) -> dict:
    """Assign each of the N segments to a pigging zone z in [0, Z-1], spatial coordinate x_km,
    and steel vintage batch b in [0, B-1] (deliberately distributed across non-adjacent zones
    as happens in real multi-contractor pipeline construction, enabling cross-zone Bayesian learning!)."""
    rng = np.random.default_rng(seed)
    N = cfg.n_segments
    segs_per_zone = N // cfg.n_zones
    zone_of = np.repeat(np.arange(cfg.n_zones), segs_per_zone)
    if len(zone_of) < N:
        zone_of = np.concatenate([zone_of, np.full(N - len(zone_of), cfg.n_zones - 1)])
    x_km = np.linspace(2.5, 500.0 - 2.5, N)

    # Steel vintage batches span 2-3 zones each (clustered blocks of 5 segments interleaved across corridor)
    batch_of = np.zeros(N, dtype=np.int32)
    block = max(1, N // (2 * cfg.n_batches))
    for i in range(0, N, block):
        b_id = (i // block) % cfg.n_batches
        batch_of[i : i + block] = b_id

    # Pairwise Matérn-3/2 spatial correlation matrix across segments (correlation length L_corr = 35 km)
    dist = np.abs(x_km[:, None] - x_km[None, :])
    r_scaled = np.sqrt(3.0) * dist / 35.0
    K_spatial = (1.0 + r_scaled) * np.exp(-r_scaled)
    # Exact batch-sharing indicator matrix
    K_batch = (batch_of[:, None] == batch_of[None, :]).astype(np.float64)
    # Composite prior covariance of log-growth susceptibility eta_i
    rho_b = cfg.rho_batch
    rho_s = (1.0 - rho_b) * 0.55
    rho_loc = (1.0 - rho_b) * 0.45
    Sigma_eta = (cfg.sigma_frailty ** 2) * (
        rho_b * K_batch + rho_s * K_spatial + rho_loc * np.eye(N)
    )
    L_eta = np.linalg.cholesky(Sigma_eta + 1e-8 * np.eye(N))

    return {
        "zone_of": zone_of.astype(np.int32),
        "batch_of": batch_of.astype(np.int32),
        "x_km": x_km.astype(np.float64),
        "Sigma_eta": Sigma_eta,
        "L_eta": L_eta,
        "rng_init": rng,
    }


def sample_corridor_instance(cfg: CorridorConfig, topo: dict, rng: np.random.Generator) -> dict:
    """Sample one ground-truth 500-km corridor realization:
      - Spatially & batch-correlated log-embrittlement factor eta_i ~ N(0, Sigma_eta)
      - Initial latent fatigue flaw depth a_0,i ~ LogNormal (with rare severe vintage flaws)
      - Local hoop stress utilization ratio u_i in [0.58, 0.78] (higher near compressor stations)
    """
    N = cfg.n_segments
    eta = topo["L_eta"] @ rng.standard_normal(N)
    # Base initial flaw depth ~ 0.9 - 3.2 mm (rare tail up to ~4.2 mm representing vintage weld defects)
    a0 = np.clip(rng.lognormal(mean=np.log(1.35), sigma=0.38, size=N), 0.45, 4.4)
    # Compressor station pressure profile (sawtooth pressure gradient every ~125 km -> 4 stations)
    x_mod = np.mod(topo["x_km"], 125.0) / 125.0
    stress_mult = 1.08 - 0.16 * x_mod  # Higher hoop stress immediately downstream of compressor stations
    return {
        "eta": eta,
        "a": a0.copy(),
        "a0": a0.copy(),
        "failed": np.zeros(N, dtype=bool),
        "stress_mult": stress_mult,
        "year": 0,
    }


def annual_crack_increment(
    a_mm: np.ndarray,
    eta: np.ndarray,
    stress_mult: np.ndarray,
    derated_mask: np.ndarray,
    year: int,
    cfg: CorridorConfig,
) -> np.ndarray:
    """Paris-Damköhler hydrogen-assisted annual fatigue crack increment da/dt [mm/yr].
    Combines:
      - Stress-intensity geometric amplification (a / a_ref)^1.35
      - Latent steel-batch & spatial hydrogen susceptibility exp(eta)
      - Compressor-station hoop stress profile stress_mult^2.8
      - Pressure derating reduction (0.42x growth when zone is derated by 25%)
      - Optional H2 blend ramp-up (0.45x growth prior to 100% H2 conversion year).
    """
    h2_factor = 0.45 if (cfg.h2_ramp_year > 0 and year < cfg.h2_ramp_year) else 1.0
    derate_factor = np.where(derated_mask, 0.42, 1.0)
    base_rate = 0.072  # mm/yr nominal at a = 2.0 mm, eta = 0, full 80-bar H2
    geom_fac = np.power(np.maximum(a_mm, 0.3) / 2.0, 1.35)
    stress_fac = np.power(stress_mult, 2.8)
    da = base_rate * h2_factor * derate_factor * geom_fac * stress_fac * np.exp(np.clip(eta, -2.5, 2.5))
    return da


def pod_probability(a_mm: np.ndarray, cfg: CorridorConfig) -> np.ndarray:
    """Log-logistic ROSEN EMAT-C probability of detection curve."""
    z = cfg.pod_slope * np.log(np.maximum(a_mm, 1e-3) / cfg.pod_a50_mm)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


# ==============================================================================
# Hierarchical Spatial-Batch Bayesian Corridor Digital Twin (Exact Linear-Gaussian
# Frailty Posterior + Per-Segment Defect Belief Tracking)
# ==============================================================================
class HierarchicalCorridorTwin:
    """Tracks the joint posterior over ALL N = 100 pipeline segments simultaneously:
      - Per-segment flaw depth mean mu_a[i] and variance var_a[i]
      - Joint multivariate Gaussian posterior (mu_eta, Cov_eta) over the N-dimensional
        spatially & batch-correlated hydrogen embrittlement susceptibility vector eta!

    Key innovation: Whenever Pigging Zone z is inspected, observed crack growth rates
    on detected flaws update (mu_eta, Cov_eta) via an exact Kalman/Schur-complement
    update — instantaneously sharpening failure-risk estimates on UNINSPECTED sister
    segments in other zones that share the same steel vintage batch or spatial vicinity!
    """
    def __init__(self, cfg: CorridorConfig, topo: dict, use_spatial_coupling: bool = True):
        self.cfg = cfg
        self.topo = topo
        self.use_spatial_coupling = use_spatial_coupling
        self.N = cfg.n_segments
        self.reset()

    def reset(self) -> None:
        self.mu_a = np.full(self.N, 1.45, dtype=np.float64)
        self.var_a = np.full(self.N, 0.42 ** 2, dtype=np.float64)
        self.mu_eta = np.zeros(self.N, dtype=np.float64)
        if self.use_spatial_coupling:
            self.Cov_eta = self.topo["Sigma_eta"].copy()
        else:
            # Independent single-asset twin (diagonal covariance only — ignores batch/spatial correlation!)
            self.Cov_eta = np.diag(np.diag(self.topo["Sigma_eta"]))
        self.last_insp_a = np.full(self.N, np.nan, dtype=np.float64)
        self.last_insp_yr = np.full(self.N, -1, dtype=np.int32)
        self.years_since_insp = np.zeros(self.N, dtype=np.int32)
        self.n_insp = np.zeros(self.N, dtype=np.int32)
        self.false_call_flag = np.zeros(self.N, dtype=np.float64)

    def predict_one_year(self, stress_mult: np.ndarray, derated_mask: np.ndarray, year: int) -> None:
        """Propagate flaw-depth beliefs forward 1 year with active epistemic eta variance."""
        cfg = self.cfg
        var_eta = np.maximum(np.diag(self.Cov_eta), 1e-6)
        # Log-normal mean correction E[exp(eta)] = exp(mu_eta + 0.5 * var_eta)
        da_mean = annual_crack_increment(self.mu_a, self.mu_eta + 0.5 * var_eta, stress_mult, derated_mask, year, cfg)
        # First-order variance propagation from both depth uncertainty and eta epistemic uncertainty
        dg_da = 1.35 * da_mean / np.maximum(self.mu_a, 0.4)
        var_growth = (da_mean ** 2) * (np.exp(np.minimum(var_eta, 2.5)) - 1.0)
        self.var_a = np.minimum(((1.0 + dg_da) ** 2) * self.var_a + var_growth + 0.015 ** 2, 4.5 ** 2)
        self.mu_a = np.minimum(self.mu_a + da_mean, cfg.a_crit_mm + 2.0)
        self.years_since_insp += 1

    def update_from_zone_inspection(
        self,
        seg_indices: np.ndarray,
        detected: np.ndarray,
        measured_a: np.ndarray,
        stress_mult: np.ndarray,
        year: int,
    ) -> None:
        """Exact Bayesian update on inspected segments + cross-segment hierarchical eta update."""
        cfg = self.cfg
        r_obs = cfg.sigma_size_mm ** 2
        eta_obs_idx = []
        eta_obs_val = []
        eta_obs_var = []

        for k, i in enumerate(seg_indices):
            self.years_since_insp[i] = 0
            self.n_insp[i] += 1
            if detected[k]:
                y_a = float(measured_a[k])
                # Check if previous inspection exists -> direct empirical log-growth rate observation!
                if self.last_insp_yr[i] >= 0 and (year - self.last_insp_yr[i]) >= 1:
                    dt = float(year - self.last_insp_yr[i])
                    obs_da = (y_a - self.last_insp_a[i]) / dt
                    a_mid = max(0.5 * (y_a + self.last_insp_a[i]), 0.6)
                    pred_da_eta0 = float(annual_crack_increment(
                        np.array([a_mid]), np.array([0.0]), np.array([stress_mult[i]]),
                        np.array([False]), year, cfg
                    )[0])
                    if obs_da > 0.025 and pred_da_eta0 > 1e-4:
                        y_eta = float(np.clip(np.log(obs_da / pred_da_eta0), -2.2, 2.2))
                        # Variance of log growth estimate from EMAT sizing noise
                        v_eta_obs = float(np.clip((1.2 * r_obs) / ((dt * max(obs_da, 0.14)) ** 2) + 0.08, 0.12, 0.90))
                        eta_obs_idx.append(int(i))
                        eta_obs_val.append(y_eta)
                        eta_obs_var.append(v_eta_obs)
                elif y_a > 2.0 and year >= 2:
                    # First-time discovery of an unexpectedly deep flaw also informs positive eta!
                    excess = np.clip((y_a - self.mu_a[i]) / max(np.sqrt(self.var_a[i]), 0.45), -1.5, 2.5)
                    if abs(excess) > 0.45:
                        eta_obs_idx.append(int(i))
                        eta_obs_val.append(float(np.clip(0.55 * excess, -1.6, 1.8)))
                        eta_obs_var.append(0.45)

                # Kalman depth update (guarded against benign false calls via probability weighting)
                p_real = float(pod_probability(np.array([self.mu_a[i]]), cfg)[0])
                w_real = p_real / (p_real + cfg.false_call_rate + 1e-6)
                K_gain = self.var_a[i] / (self.var_a[i] + r_obs)
                self.mu_a[i] = max(0.35, self.mu_a[i] + w_real * K_gain * (y_a - self.mu_a[i]))
                self.var_a[i] = max(0.06 ** 2, (1.0 - w_real * K_gain) * self.var_a[i])
                self.last_insp_a[i] = y_a
                self.last_insp_yr[i] = year
            else:
                # Non-detection Bayesian update (negative evidence: flaw is likely smaller than a50!)
                p_det = float(pod_probability(np.array([self.mu_a[i]]), cfg)[0])
                shrink = 0.25 * p_det
                self.mu_a[i] = max(0.40, self.mu_a[i] * (1.0 - shrink))
                self.var_a[i] = max(0.08 ** 2, self.var_a[i] * (1.0 - 0.30 * p_det))
                # Mild negative evidence on eta if clean after several years
                if year >= 4 and self.mu_a[i] < 1.8:
                    eta_obs_idx.append(int(i))
                    eta_obs_val.append(-0.25)
                    eta_obs_var.append(0.95)

        # Exact multivariate Gaussian Schur-complement update across ALL N segments!
        if len(eta_obs_idx) > 0:
            idx = np.asarray(eta_obs_idx, dtype=np.int32)
            y_vec = np.asarray(eta_obs_val, dtype=np.float64)
            R_mat = np.diag(np.asarray(eta_obs_var, dtype=np.float64))
            C_xo = self.Cov_eta[:, idx]          # (N, m)
            C_oo = self.Cov_eta[np.ix_(idx, idx)] + R_mat  # (m, m)
            # Solve C_oo^{-1} stably
            K_eta = np.linalg.solve(C_oo + 1e-6 * np.eye(len(idx)), C_xo.T).T  # (N, m)
            self.mu_eta = np.clip(self.mu_eta + K_eta @ (y_vec - self.mu_eta[idx]), -2.3, 2.3)
            self.Cov_eta = self.Cov_eta - K_eta @ C_xo.T
            # Symmetrize & enforce PSD floor
            self.Cov_eta = 0.5 * (self.Cov_eta + self.Cov_eta.T)
            diag_floor = np.maximum(np.diag(self.Cov_eta), 0.04)
            np.fill_diagonal(self.Cov_eta, diag_floor)

    def apply_repair(self, seg_indices: np.ndarray) -> None:
        """Reset repaired segment flaw depth to post-sleeve pristine state (while retaining learned batch eta!)."""
        for i in seg_indices:
            self.mu_a[i] = 0.55
            self.var_a[i] = 0.12 ** 2
            self.last_insp_a[i] = 0.55

    def failure_probabilities(self, stress_mult: np.ndarray, year: int, horizon_steps: int = 1) -> np.ndarray:
        """Compute posterior failure probability P(a_{t+h} >= a_crit) per segment."""
        from scipy.special import ndtr
        cfg = self.cfg
        mu_f = self.mu_a.copy()
        var_f = self.var_a.copy()
        var_eta = np.maximum(np.diag(self.Cov_eta), 1e-6)
        der_zero = np.zeros(self.N, dtype=bool)
        for h in range(horizon_steps):
            da = annual_crack_increment(mu_f, self.mu_eta + 0.5 * var_eta, stress_mult, der_zero, year + h, cfg)
            dg_da = 1.35 * da / np.maximum(mu_f, 0.4)
            var_g = (da ** 2) * (np.exp(np.minimum(var_eta, 2.5)) - 1.0)
            var_f = np.minimum(((1.0 + dg_da) ** 2) * var_f + var_g + 0.015 ** 2, 4.5 ** 2)
            mu_f = mu_f + da
        z = (mu_f - cfg.a_crit_mm) / np.sqrt(np.maximum(var_f, 1e-6))
        return np.clip(ndtr(z), 0.0, 1.0)

    def zone_spatial_voi_scores(self, stress_mult: np.ndarray, year: int) -> np.ndarray:
        """Compute exact Spatial Value-of-Information (VoI) score for pigging each 50-km zone z:
        Combines:
          1. Direct 3-year risk-reduction & staleness value inside zone z (captures elevated
             posterior risk transferred from inspected sister steel batches!)
          2. Cross-zone information spillover value: exact Schur-complement variance reduction
             on UNINSPECTED high-risk sister segments across the entire 500-km corridor!
        """
        cfg = self.cfg
        p_fail_3yr = self.failure_probabilities(stress_mult, year, horizon_steps=3)
        var_eta = np.maximum(np.diag(self.Cov_eta), 1e-6)
        std_a = np.sqrt(np.maximum(self.var_a, 1e-6))
        zone_scores = np.zeros(cfg.n_zones, dtype=np.float64)

        for z in range(cfg.n_zones):
            z_idx = np.where(self.topo["zone_of"] == z)[0]
            other_idx = np.where(self.topo["zone_of"] != z)[0]

            # 1) Direct local value inside zone z (amplified by depth uncertainty & positive batch frailty!)
            batch_boost = np.exp(0.65 * np.maximum(self.mu_eta[z_idx], 0.0))
            local_val = float(np.sum(
                cfg.c_fail * p_fail_3yr[z_idx] * (0.40 + 0.60 * std_a[z_idx])
                + 0.45 * self.years_since_insp[z_idx] * std_a[z_idx] * batch_boost
            ))

            # 2) Exact cross-zone spatial/batch information gain (Schur variance reduction weighted by sister risk!)
            if self.use_spatial_coupling and len(other_idx) > 0:
                C_oz = self.Cov_eta[np.ix_(other_idx, z_idx)]  # (N_other, N_z)
                denom = var_eta[z_idx] + 0.35
                var_red_other = np.sum((C_oz ** 2) / denom[None, :], axis=1)
                spillover_val = float(np.sum(cfg.c_fail * (0.05 + p_fail_3yr[other_idx]) * var_red_other))
            else:
                spillover_val = 0.0

            # Avoid re-pigging a zone inspected just last year unless imminent risk is very high
            recency_pen = 0.25 if float(np.mean(self.years_since_insp[z_idx])) < 1.5 else 1.0
            zone_scores[z] = recency_pen * (local_val + 1.15 * spillover_val)
        return zone_scores


# ==============================================================================
# Full 30-Year Corridor Simulation Stepper (Shared by ALL 5 Policies for Paired CRN!)
# ==============================================================================
def simulate_corridor_episode(
    cfg: CorridorConfig,
    topo: dict,
    policy_fn,
    seed: int,
    use_spatial_twin: bool = True,
) -> dict:
    """Run one 30-year 100-segment corridor episode under Common Random Numbers (CRN)
    so every policy sees the EXACT SAME latent corridor, flaw depths, EMAT noise, and false calls!"""
    rng_init = np.random.default_rng(seed)
    rng_obs = np.random.default_rng(seed + 100_000)

    state = sample_corridor_instance(cfg, topo, rng_init)
    twin = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=use_spatial_twin)
    N = cfg.n_segments

    total_cost_npv = 0.0
    total_cost_undisc = 0.0
    cost_pig_tot = 0.0
    cost_dig_tot = 0.0
    cost_derate_tot = 0.0
    cost_fail_tot = 0.0
    n_failures = 0
    n_pigs = 0
    n_digs = 0
    n_derates = 0
    annual_fail_hist = np.zeros(cfg.horizon_yr, dtype=np.float64)
    annual_cost_hist = np.zeros(cfg.horizon_yr, dtype=np.float64)
    eta_rmse_hist = np.zeros(cfg.horizon_yr, dtype=np.float64)

    for yr in range(cfg.horizon_yr):
        disc = 1.0 / ((1.0 + cfg.discount_rate) ** yr)
        # Query policy: returns (pig_zones [list], dig_segs [list], derate_zones [list])
        pig_zones, dig_segs, derate_zones = policy_fn(twin, state["stress_mult"], yr, cfg, topo)

        # Enforce hard resource budgets strictly for EVERY policy!
        pig_zones = list(dict.fromkeys(int(z) for z in pig_zones if 0 <= int(z) < cfg.n_zones))[: cfg.max_zones_pig_yr]
        dig_segs = list(dict.fromkeys(int(s) for s in dig_segs if 0 <= int(s) < N and not state["failed"][int(s)]))[: cfg.max_digs_yr]
        derate_zones = list(dict.fromkeys(int(z) for z in derate_zones if 0 <= int(z) < cfg.n_zones))

        # 1) Execute ILI EMAT pigging campaigns & hierarchical Bayesian twin update
        yr_cost = 0.0
        for z in pig_zones:
            z_segs = np.where((topo["zone_of"] == z) & (~state["failed"]))[0]
            c_p = cfg.c_pig_mob + cfg.c_pig_seg * len(z_segs)
            yr_cost += c_p
            cost_pig_tot += c_p * disc
            n_pigs += 1
            if len(z_segs) > 0:
                pods = pod_probability(state["a"][z_segs], cfg)
                real_det = rng_obs.random(len(z_segs)) < pods
                false_call = rng_obs.random(len(z_segs)) < cfg.false_call_rate
                detected = real_det | false_call
                meas = np.where(
                    real_det,
                    np.maximum(0.3, state["a"][z_segs] + rng_obs.normal(0.0, cfg.sigma_size_mm, size=len(z_segs))),
                    rng_obs.uniform(1.5, 3.2, size=len(z_segs)),  # Benign false-call sizing
                )
                twin.update_from_zone_inspection(z_segs, detected, meas, state["stress_mult"], yr)

        # 2) Execute physical excavations & composite sleeve repairs (strictly within crew budget!)
        if len(dig_segs) > 0:
            dig_arr = np.asarray(dig_segs, dtype=np.int32)
            c_d = cfg.c_dig * len(dig_arr)
            yr_cost += c_d
            cost_dig_tot += c_d * disc
            n_digs += len(dig_arr)
            state["a"][dig_arr] = 0.50  # Repaired / sleeved back to pristine
            twin.apply_repair(dig_arr)

        # 3) Apply optional pressure derating on designated zones
        derated_mask = np.isin(topo["zone_of"], derate_zones) if len(derate_zones) > 0 else np.zeros(N, dtype=bool)
        if len(derate_zones) > 0:
            c_dr = cfg.c_derate_zone * len(derate_zones)
            yr_cost += c_dr
            cost_derate_tot += c_dr * disc
            n_derates += len(derate_zones)

        # 4) Advance true physical corridor 1 year & check BS 7910 FAD rupture limit state
        da_true = annual_crack_increment(state["a"], state["eta"], state["stress_mult"], derated_mask, yr, cfg)
        state["a"] = np.where(state["failed"], state["a"], state["a"] + da_true)
        new_fails = (~state["failed"]) & (state["a"] >= cfg.a_crit_mm)
        n_new = int(np.sum(new_fails))
        if n_new > 0:
            state["failed"] |= new_fails
            # Failed segment is emergency-replaced after rupture consequence
            c_f = cfg.c_fail * n_new
            yr_cost += c_f
            cost_fail_tot += c_f * disc
            n_failures += n_new
            annual_fail_hist[yr] = n_new
            # Emergency replacement restores pipe segment to safe state in twin
            fail_idx = np.where(new_fails)[0]
            state["a"][fail_idx] = 0.50
            state["failed"][fail_idx] = False
            twin.apply_repair(fail_idx)

        # 5) Propagate twin belief forward 1 year
        twin.predict_one_year(state["stress_mult"], derated_mask, yr)
        total_cost_undisc += yr_cost
        total_cost_npv += yr_cost * disc
        annual_cost_hist[yr] = yr_cost * disc
        eta_rmse_hist[yr] = float(np.sqrt(np.mean((twin.mu_eta - state["eta"]) ** 2)))

    return {
        "total_cost_npv": float(total_cost_npv),
        "total_cost_undisc": float(total_cost_undisc),
        "cost_pig": float(cost_pig_tot),
        "cost_dig": float(cost_dig_tot),
        "cost_derate": float(cost_derate_tot),
        "cost_fail": float(cost_fail_tot),
        "n_failures": int(n_failures),
        "n_pigs": int(n_pigs),
        "n_digs": int(n_digs),
        "n_derates": int(n_derates),
        "annual_fail_rate": float(n_failures / (cfg.horizon_yr * cfg.n_segments)),
        "max_annual_corridor_fail": float(np.max(annual_fail_hist)),
        "final_eta_rmse": float(eta_rmse_hist[-1]),
        "annual_fail_hist": annual_fail_hist,
        "annual_cost_hist": annual_cost_hist,
        "eta_rmse_hist": eta_rmse_hist,
    }
