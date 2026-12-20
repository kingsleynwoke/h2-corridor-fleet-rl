"""Five Fleet-Scale Corridor Integrity & Inspection Policies for Paper 08:
  1. PeriodicZoneTSO         : Statutory 5-year rotating zone pigging + fixed depth threshold repair
  2. MyopicGreedyRBI         : Standard industrial myopic risk-ranking RBI (ignores spatial VoI)
  3. IndependentAssetPOMDP   : Single-asset optimal policy applied independently (no spatial batch coupling)
  4. ConstrainedDeepRLPolicy : PyTorch Risk-Constrained Primal-Dual Actor-Critic / Policy-Gradient
                               agent trained with an adaptive Lagrangian safety multiplier lambda_t
                               to minimize corridor NPV cost subject to annual rupture risk cap!
  5. SpatialWhittleFleetPOMDP: Proposed Hierarchical Spatial-VoI Whittle-Index Fleet POMDP combining
                               closed-form Whittle excavation priority indices + cross-zone spatial
                               Value-of-Information pigging selection under hard crew/pig budgets.
"""
from __future__ import annotations
import torch  # Import torch first on Windows
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.corridor_env import (
    CorridorConfig,
    HierarchicalCorridorTwin,
    annual_crack_increment,
    build_corridor_topology,
    sample_corridor_instance,
    pod_probability,
)


# ------------------------------------------------------------------------------
# 1. Policy 1: Statutory Periodic 5-Year Zone Pigging (TSO Industry Baseline)
# ------------------------------------------------------------------------------
def make_periodic_tso_policy(dig_thresh_mm: float = 4.6):
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        # Rotate 2 zones per year so all 10 zones (500 km) are pigged every 5 years
        start_z = (yr * 2) % cfg.n_zones
        pig_zones = [(start_z + k) % cfg.n_zones for k in range(min(2, cfg.max_zones_pig_yr))]
        # Repair deepest segments exceeding threshold (capped at annual crew budget)
        cand = np.where(twin.mu_a >= dig_thresh_mm)[0]
        if len(cand) > 0:
            order = cand[np.argsort(-twin.mu_a[cand])]
            dig_segs = order[: cfg.max_digs_yr].tolist()
        else:
            dig_segs = []
        return pig_zones, dig_segs, []
    return _policy


# ------------------------------------------------------------------------------
# 2. Policy 2: Myopic Risk-Ranking Greedy RBI (Standard Industrial RBI)
# ------------------------------------------------------------------------------
def make_myopic_greedy_rbi_policy(pig_risk_thresh: float = 0.015, dig_risk_thresh: float = 0.012):
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        p1 = twin.failure_probabilities(stress_mult, yr, horizon_steps=1)
        p2 = twin.failure_probabilities(stress_mult, yr, horizon_steps=2)
        # Excavate highest immediate risk segments exceeding threshold
        cand_dig = np.where(p1 >= dig_risk_thresh)[0]
        dig_segs = cand_dig[np.argsort(-p1[cand_dig])[: cfg.max_digs_yr]].tolist() if len(cand_dig) > 0 else []

        # Pig zones purely by sum of local 2-yr risk (ignores cross-zone spatial VoI & pig setup amortization!)
        z_risk = np.array([float(np.sum(p2[topo["zone_of"] == z])) for z in range(cfg.n_zones)])
        cand_z = np.where(z_risk >= pig_risk_thresh)[0]
        pig_zones = cand_z[np.argsort(-z_risk[cand_z])[: cfg.max_zones_pig_yr]].tolist() if len(cand_z) > 0 else []
        return pig_zones, dig_segs, []
    return _policy


# ------------------------------------------------------------------------------
# 3. Policy 3: Independent Single-Asset POMDP (Ignores Spatial Batch Coupling!)
#    Note: Evaluated with use_spatial_twin=False so each segment updates alone!
# ------------------------------------------------------------------------------
def make_independent_pomdp_policy(r_dig: float = 0.0085, r_pig_zone: float = 0.022):
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        p1 = twin.failure_probabilities(stress_mult, yr, horizon_steps=1)
        p2 = twin.failure_probabilities(stress_mult, yr, horizon_steps=2)
        # Single-asset excavation priority: E[averted 2-yr failure cost] / C_dig
        whittle_dig = cfg.c_fail * (0.65 * p1 + 0.35 * p2) - cfg.c_dig
        cand_dig = np.where(p1 >= r_dig)[0]
        dig_segs = cand_dig[np.argsort(-whittle_dig[cand_dig])[: cfg.max_digs_yr]].tolist() if len(cand_dig) > 0 else []

        # Independent zone inspection trigger: sum of local risk + age uncertainty (NO cross-zone VoI)
        z_scores = np.zeros(cfg.n_zones)
        for z in range(cfg.n_zones):
            idx = np.where(topo["zone_of"] == z)[0]
            z_scores[z] = float(np.sum(p2[idx]) + 0.0025 * np.mean(twin.years_since_insp[idx]))
        cand_z = np.where(z_scores >= r_pig_zone)[0]
        pig_zones = cand_z[np.argsort(-z_scores[cand_z])[: cfg.max_zones_pig_yr]].tolist() if len(cand_z) > 0 else []
        return pig_zones, dig_segs, []
    return _policy


# ------------------------------------------------------------------------------
# 4. Policy 4: PyTorch Risk-Constrained Deep RL (Primal-Dual Lagrangian Actor)
#    Factorized Permutation-Equivariant Fleet Architecture:
#      - Zone Actor MLP  : scores each of Z=10 zones from [local risk, uncertainty, age,
#                          cross-zone batch spillover risk, remaining horizon] -> Bernoulli / Top-K pigging
#      - Segment Actor MLP: scores each of N=100 segments from [mu_a, std_a, mu_eta, std_eta,
#                          p1_fail, p2_fail, stress_mult, yr_frac] -> Top-B_dig excavations
#      - Primal-Dual Safety Multiplier lambda_safe updated by dual ascent to enforce
#        corridor failure budget <= target!
# ------------------------------------------------------------------------------
class FleetConstrainedRLAgent(nn.Module):
    """Permutation-equivariant PyTorch neural policy scalable to arbitrary corridor sizes N."""
    def __init__(self, seg_dim: int = 8, zone_dim: int = 7, hidden: int = 48):
        super().__init__()
        self.seg_net = nn.Sequential(
            nn.Linear(seg_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.zone_net = nn.Sequential(
            nn.Linear(zone_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # Learnable action thresholds (logits bias) initialized near sensible operating region
        nn.init.constant_(self.seg_net[-1].bias, -2.0)
        nn.init.constant_(self.zone_net[-1].bias, -1.2)

    def extract_features(
        self,
        twin: HierarchicalCorridorTwin,
        stress_mult: np.ndarray,
        yr: int,
        cfg: CorridorConfig,
        topo: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p1 = twin.failure_probabilities(stress_mult, yr, horizon_steps=1)
        p2 = twin.failure_probabilities(stress_mult, yr, horizon_steps=2)
        std_a = np.sqrt(np.maximum(twin.var_a, 1e-6))
        std_eta = np.sqrt(np.maximum(np.diag(twin.Cov_eta), 1e-6))
        yr_frac = float(yr) / max(cfg.horizon_yr, 1)

        seg_f = np.column_stack([
            twin.mu_a / cfg.a_crit_mm,
            std_a / 2.0,
            twin.mu_eta / 1.5,
            std_eta / 1.0,
            np.log1p(100.0 * p1),
            np.log1p(100.0 * p2),
            stress_mult,
            np.full(cfg.n_segments, yr_frac),
        ]).astype(np.float32)

        voi = twin.zone_spatial_voi_scores(stress_mult, yr)
        zone_f = np.zeros((cfg.n_zones, 7), dtype=np.float32)
        for z in range(cfg.n_zones):
            idx = np.where(topo["zone_of"] == z)[0]
            zone_f[z] = [
                float(np.max(twin.mu_a[idx]) / cfg.a_crit_mm),
                float(np.mean(std_a[idx])),
                float(np.log1p(50.0 * np.sum(p2[idx]))),
                float(np.mean(twin.years_since_insp[idx]) / 10.0),
                float(np.mean(std_eta[idx])),
                float(np.log1p(voi[z]) / 5.0),
                yr_frac,
            ]
        return torch.from_numpy(seg_f), torch.from_numpy(zone_f)

    def forward(self, seg_f: torch.Tensor, zone_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seg_logits = self.seg_net(seg_f).squeeze(-1)    # (N,)
        zone_logits = self.zone_net(zone_f).squeeze(-1) # (Z,)
        return seg_logits, zone_logits


def train_constrained_rl_agent(
    cfg: CorridorConfig,
    topo: dict,
    n_episodes: int = 90,
    lr: float = 2.5e-3,
    target_fail_budget: float = 0.08,
    seed: int = 2026,
) -> tuple[FleetConstrainedRLAgent, list[dict]]:
    """Train FleetConstrainedRLAgent via safe offline-to-online Primal-Dual Policy Optimization:
      Stage 1 (Safe BC warm-start): Initialize neural zone/segment actors on risk-aware
              demonstrations so exploration never collapses to zero-maintenance failure.
      Stage 2 (Primal-Dual RL): Optimize discounted corridor NPV cost + adaptive Lagrangian
              safety multiplier lambda_t with entropy regularization & baseline variance reduction.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = FleetConstrainedRLAgent()

    # --- Stage 1: Safe Risk-Aware Warm-Start (25 synthetic corridor trajectories) ---
    opt_bc = torch.optim.AdamW(agent.parameters(), lr=6.0e-3, weight_decay=1e-4)
    teacher = make_myopic_greedy_rbi_policy(pig_risk_thresh=0.012, dig_risk_thresh=0.008)
    bc_s_x, bc_s_y, bc_z_x, bc_z_y = [], [], [], []
    for ep_bc in range(18):
        ri = np.random.default_rng(7000 + ep_bc)
        ro = np.random.default_rng(8000 + ep_bc)
        st = sample_corridor_instance(cfg, topo, ri)
        tw = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=True)
        for yr in range(0, cfg.horizon_yr, 2):
            sf, zf = agent.extract_features(tw, st["stress_mult"], yr, cfg, topo)
            pz, ds, _ = teacher(tw, st["stress_mult"], yr, cfg, topo)
            ys = np.zeros(cfg.n_segments, dtype=np.float32)
            yz = np.zeros(cfg.n_zones, dtype=np.float32)
            if ds:
                ys[ds] = 1.0
            if pz:
                yz[pz] = 1.0
            bc_s_x.append(sf)
            bc_s_y.append(torch.from_numpy(ys))
            bc_z_x.append(zf)
            bc_z_y.append(torch.from_numpy(yz))
            # Advance environment 2 years
            for z in pz[: cfg.max_zones_pig_yr]:
                z_segs = np.where(topo["zone_of"] == z)[0]
                pods = pod_probability(st["a"][z_segs], cfg)
                rdet = ro.random(len(z_segs)) < pods
                det = rdet | (ro.random(len(z_segs)) < cfg.false_call_rate)
                meas = np.where(rdet, np.maximum(0.3, st["a"][z_segs] + ro.normal(0.0, cfg.sigma_size_mm, size=len(z_segs))), ro.uniform(1.5, 3.2, size=len(z_segs)))
                tw.update_from_zone_inspection(z_segs, det, meas, st["stress_mult"], yr)
            if ds:
                st["a"][ds] = 0.50
                tw.apply_repair(ds)
            for _ in range(2):
                der0 = np.zeros(cfg.n_segments, dtype=bool)
                st["a"] += annual_crack_increment(st["a"], st["eta"], st["stress_mult"], der0, yr, cfg)
                st["a"] = np.where(st["a"] >= cfg.a_crit_mm, 0.50, st["a"])
                tw.predict_one_year(st["stress_mult"], der0, yr)

    SX = torch.cat(bc_s_x, dim=0)
    SY = torch.cat(bc_s_y, dim=0)
    ZX = torch.cat(bc_z_x, dim=0)
    ZY = torch.cat(bc_z_y, dim=0)
    pw_s = torch.tensor([min(12.0, float((1.0 - SY.mean()) / max(SY.mean(), 0.02)))])
    pw_z = torch.tensor([min(6.0, float((1.0 - ZY.mean()) / max(ZY.mean(), 0.05)))])
    for _ in range(60):
        opt_bc.zero_grad()
        ls = F.binary_cross_entropy_with_logits(agent.seg_net(SX).squeeze(-1), SY, pos_weight=pw_s)
        lz = F.binary_cross_entropy_with_logits(agent.zone_net(ZX).squeeze(-1), ZY, pos_weight=pw_z)
        (ls + lz).backward()
        opt_bc.step()

    # --- Stage 2: Primal-Dual Risk-Constrained Policy Optimization ---
    opt = torch.optim.AdamW(agent.parameters(), lr=lr, weight_decay=1e-4)
    lambda_safe = 1.2
    baseline_ret = 600.0
    history = []

    for ep in range(n_episodes):
        rng_i = np.random.default_rng(10_000 + ep)
        rng_o = np.random.default_rng(20_000 + ep)
        state = sample_corridor_instance(cfg, topo, rng_i)
        twin = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=True)

        log_probs = []
        entropies = []
        ep_cost = 0.0
        ep_fails = 0

        for yr in range(cfg.horizon_yr):
            disc = 1.0 / ((1.0 + cfg.discount_rate) ** yr)
            sf, zf = agent.extract_features(twin, state["stress_mult"], yr, cfg, topo)
            s_log, z_log = agent(sf, zf)
            p_seg = torch.clamp(torch.sigmoid(s_log), 1e-3, 1.0 - 1e-3)
            p_zone = torch.clamp(torch.sigmoid(z_log), 1e-3, 1.0 - 1e-3)

            dist_s = torch.distributions.Bernoulli(probs=p_seg)
            dist_z = torch.distributions.Bernoulli(probs=p_zone)
            a_seg = dist_s.sample()
            a_zone = dist_z.sample()
            log_probs.append(dist_s.log_prob(a_seg).mean() + dist_z.log_prob(a_zone).mean())
            entropies.append(dist_s.entropy().mean() + dist_z.entropy().mean())

            sel_z = np.where(a_zone.detach().numpy() > 0.5)[0]
            if len(sel_z) > cfg.max_zones_pig_yr:
                sel_z = sel_z[np.argsort(-p_zone.detach().numpy()[sel_z])[: cfg.max_zones_pig_yr]]
            sel_s = np.where(a_seg.detach().numpy() > 0.5)[0]
            if len(sel_s) > cfg.max_digs_yr:
                sel_s = sel_s[np.argsort(-p_seg.detach().numpy()[sel_s])[: cfg.max_digs_yr]]

            yr_c = 0.0
            for z in sel_z:
                z_segs = np.where(topo["zone_of"] == z)[0]
                yr_c += cfg.c_pig_mob + cfg.c_pig_seg * len(z_segs)
                pods = pod_probability(state["a"][z_segs], cfg)
                real_det = rng_o.random(len(z_segs)) < pods
                false_c = rng_o.random(len(z_segs)) < cfg.false_call_rate
                det = real_det | false_c
                meas = np.where(
                    real_det,
                    np.maximum(0.3, state["a"][z_segs] + rng_o.normal(0.0, cfg.sigma_size_mm, size=len(z_segs))),
                    rng_o.uniform(1.5, 3.2, size=len(z_segs)),
                )
                twin.update_from_zone_inspection(z_segs, det, meas, state["stress_mult"], yr)

            if len(sel_s) > 0:
                yr_c += cfg.c_dig * len(sel_s)
                state["a"][sel_s] = 0.50
                twin.apply_repair(sel_s)

            der_zero = np.zeros(cfg.n_segments, dtype=bool)
            da = annual_crack_increment(state["a"], state["eta"], state["stress_mult"], der_zero, yr, cfg)
            state["a"] += da
            fails = state["a"] >= cfg.a_crit_mm
            nf = int(np.sum(fails))
            if nf > 0:
                yr_c += cfg.c_fail * nf
                ep_fails += nf
                f_idx = np.where(fails)[0]
                state["a"][f_idx] = 0.50
                twin.apply_repair(f_idx)

            twin.predict_one_year(state["stress_mult"], der_zero, yr)
            ep_cost += yr_c * disc

        aug_cost = ep_cost + lambda_safe * 120.0 * max(0.0, ep_fails - target_fail_budget)
        if ep == 0:
            baseline_ret = aug_cost
        adv = float(np.clip((aug_cost - baseline_ret) / 250.0, -2.5, 2.5))
        baseline_ret = 0.88 * baseline_ret + 0.12 * aug_cost

        loss = adv * torch.stack(log_probs).sum() - 0.012 * torch.stack(entropies).sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        opt.step()

        lambda_safe = float(np.clip(lambda_safe + 0.06 * (ep_fails - target_fail_budget), 0.2, 6.0))
        history.append({"episode": ep + 1, "cost_npv": ep_cost, "fails": ep_fails, "lambda_safe": lambda_safe})

    agent.eval()
    return agent, history


def make_rl_policy(agent: FleetConstrainedRLAgent, seg_thresh: float = 0.45, zone_thresh: float = 0.45):
    @torch.no_grad()
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        sf, zf = agent.extract_features(twin, stress_mult, yr, cfg, topo)
        s_log, z_log = agent(sf, zf)
        p_s = torch.sigmoid(s_log).numpy()
        p_z = torch.sigmoid(z_log).numpy()

        cand_s = np.where(p_s >= seg_thresh)[0]
        dig_segs = cand_s[np.argsort(-p_s[cand_s])[: cfg.max_digs_yr]].tolist() if len(cand_s) > 0 else []
        cand_z = np.where(p_z >= zone_thresh)[0]
        pig_zones = cand_z[np.argsort(-p_z[cand_z])[: cfg.max_zones_pig_yr]].tolist() if len(cand_z) > 0 else []
        return pig_zones, dig_segs, []
    return _policy


# ------------------------------------------------------------------------------
# 5. Policy 5 (PROPOSED): Hierarchical Spatial-VoI Whittle-Index Fleet POMDP
#    Combines:
#      (a) Closed-form Restless-Bandit Whittle priority index for excavation under
#          hard annual crew capacity B_dig (accounts for multi-year avoided rupture
#          risk + growth acceleration + remaining corridor life!)
#      (b) Exact Cross-Zone Spatial Value-of-Information (VoI) pigging index
#          accounting for fixed 50-km launcher-receiver mobilization cost C_mob
#          and Bayesian variance reduction on UNINSPECTED sister steel batches!
#      (c) Emergency overflow zone derating ONLY if critical segments exceed B_dig!
# ------------------------------------------------------------------------------
def make_spatial_whittle_pomdp_policy(
    w_dig_thresh: float = 0.30,
    voi_pig_thresh: float = 4.5,
    derate_overflow_risk: float = 0.06,
):
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        rem_yr = max(1, cfg.horizon_yr - yr)
        # 1) Closed-form Whittle excavation index W_dig(i) = marginal NPV risk averted / C_dig
        p1 = twin.failure_probabilities(stress_mult, yr, horizon_steps=1)
        p2 = twin.failure_probabilities(stress_mult, yr, horizon_steps=min(2, rem_yr))
        p3 = twin.failure_probabilities(stress_mult, yr, horizon_steps=min(3, rem_yr))
        # Net benefit-to-cost Whittle priority index
        # Marginal discounted risk reduction over next 1-3 years relative to excavation cost
        w_index = (cfg.c_fail * (0.60 * p1 + 0.28 * (p2 - p1) + 0.12 * (p3 - p2))) / max(cfg.c_dig, 1e-6)
        # Prioritize segments whose Whittle index exceeds threshold (opportunity cost of crew slot)
        cand_dig = np.where(w_index >= w_dig_thresh)[0]
        if len(cand_dig) > 0:
            ranked_dig = cand_dig[np.argsort(-w_index[cand_dig])]
            dig_segs = ranked_dig[: cfg.max_digs_yr].tolist()
            overflow_segs = ranked_dig[cfg.max_digs_yr :]
        else:
            dig_segs = []
            overflow_segs = np.array([], dtype=np.int32)

        # 2) Emergency zone derating ONLY if high-risk segments cannot fit in annual crew cap B_dig!
        derate_zones = []
        if len(overflow_segs) > 0:
            severe_ov = overflow_segs[p1[overflow_segs] >= derate_overflow_risk]
            if len(severe_ov) > 0:
                # Check if derating the overflow zone saves more expected rupture cost than C_derate_zone
                for z in np.unique(topo["zone_of"][severe_ov]):
                    z_ov = severe_ov[topo["zone_of"][severe_ov] == z]
                    if cfg.c_fail * 0.58 * float(np.sum(p1[z_ov])) > cfg.c_derate_zone:
                        derate_zones.append(int(z))

        # 3) Exact Cross-Zone Spatial-VoI Pigging Selection (normalized by zone pigging setup cost!)
        voi_scores = twin.zone_spatial_voi_scores(stress_mult, yr)
        # Zero out zones whose top risk was just repaired if no remaining uncertainty
        segs_per_z = cfg.n_segments / cfg.n_zones
        zone_cost = cfg.c_pig_mob + cfg.c_pig_seg * segs_per_z
        # Don't pig in the final year (no future horizon to act on new information)
        if rem_yr <= 1:
            pig_zones = []
        else:
            voi_ratio = voi_scores / max(zone_cost, 1e-6)
            # Threshold scales smoothly down when remaining horizon is long, rises near end-of-life
            eff_thresh = voi_pig_thresh / max(min(rem_yr / 4.0, 1.0), 0.25)
            cand_z = np.where(voi_ratio >= eff_thresh)[0]
            pig_zones = cand_z[np.argsort(-voi_ratio[cand_z])[: cfg.max_zones_pig_yr]].tolist() if len(cand_z) > 0 else []

        return pig_zones, dig_segs, derate_zones
    return _policy
