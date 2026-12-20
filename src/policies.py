"""Six Reviewer-2-Hardened Fleet-Scale Corridor Integrity & Inspection Policies (Paper 08):
  1. Periodic 5-Yr TSO (2 zones/yr)   : Statutory 5-year rotating schedule (60 pigs / 30 yr)
  2. Periodic 3.3-Yr TSO (3 zones/yr) : Max-budget periodic schedule (90 pigs / 30 yr — proves
                                        Spatial-VoI Whittle's gain is NOT simply more pigging!)
  3. Myopic Greedy RBI                : Standard industrial 1-yr risk-ranking heuristic
  4. Matched Diagonal Whittle POMDP   : STRICTLY CONTROLLED ABLATION — identical 3-year Whittle
                                        excavation index, overflow derating, and local VoI formula,
                                        differing ONLY by diagonal Sigma_eta (no spatial/batch Schur!)
  5. Primal-Dual PPO Actor-Critic     : Competitive PyTorch Risk-Constrained PPO Actor-Critic with
                                        learned Corridor Value Critic V_psi, GAE(lambda=0.95) step
                                        advantages, clipped surrogate objective, and adaptive dual
                                        safety multiplier lambda_safe (Andriotis & Papakonstantinou style!)
  6. Spatial-VoI Whittle POMDP        : Proposed Hierarchical Spatial-Batch Twin + closed-form
                                        Whittle dig index + cross-zone Spatial-VoI pigging + derating.
"""
from __future__ import annotations
import torch  # Load torch first on Windows
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.corridor_env import (
    CorridorConfig,
    HierarchicalCorridorTwin,
    annual_crack_increment,
    pod_probability,
    sample_corridor_instance,
)


# ------------------------------------------------------------------------------
# 1 & 2. Statutory Periodic TSO Baselines (2 zones/yr = 5-Yr; 3 zones/yr = 3.3-Yr)
# ------------------------------------------------------------------------------
def make_periodic_tso_policy(dig_thresh_mm: float = 4.5, zones_per_yr: int = 2):
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        n_p = min(zones_per_yr, cfg.max_zones_pig_yr)
        start_z = (yr * n_p) % cfg.n_zones
        pig_zones = [(start_z + k) % cfg.n_zones for k in range(n_p)]
        cand = np.where(twin.mu_a >= dig_thresh_mm)[0]
        if len(cand) > 0:
            order = cand[np.argsort(-twin.mu_a[cand])]
            dig_segs = order[: cfg.max_digs_yr].tolist()
        else:
            dig_segs = []
        return pig_zones, dig_segs, []
    return _policy


# ------------------------------------------------------------------------------
# 3. Myopic Risk-Ranking Greedy RBI
# ------------------------------------------------------------------------------
def make_myopic_greedy_rbi_policy(pig_risk_thresh: float = 0.012, dig_risk_thresh: float = 0.010):
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        p1 = twin.failure_probabilities(stress_mult, yr, horizon_steps=1)
        p2 = twin.failure_probabilities(stress_mult, yr, horizon_steps=2)
        cand_dig = np.where(p1 >= dig_risk_thresh)[0]
        dig_segs = cand_dig[np.argsort(-p1[cand_dig])[: cfg.max_digs_yr]].tolist() if len(cand_dig) > 0 else []

        z_risk = np.array([float(np.sum(p2[topo["zone_of"] == z])) for z in range(cfg.n_zones)])
        cand_z = np.where(z_risk >= pig_risk_thresh)[0]
        pig_zones = cand_z[np.argsort(-z_risk[cand_z])[: cfg.max_zones_pig_yr]].tolist() if len(cand_z) > 0 else []
        return pig_zones, dig_segs, []
    return _policy


# ------------------------------------------------------------------------------
# 4 & 6. Whittle-Index Fleet POMDP (Shared EXACT Formula for BOTH:
#        - Policy 4: Matched Diagonal Whittle [evaluated with use_spatial_twin=False]
#        - Policy 6: Spatial-VoI Whittle      [evaluated with use_spatial_twin=True])
# ------------------------------------------------------------------------------
def make_spatial_whittle_pomdp_policy(
    w_dig_thresh: float = 0.16,
    voi_pig_thresh: float = 3.2,
    derate_overflow_risk: float = 0.06,
):
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        rem_yr = max(1, cfg.horizon_yr - yr)
        p1 = twin.failure_probabilities(stress_mult, yr, horizon_steps=1)
        p2 = twin.failure_probabilities(stress_mult, yr, horizon_steps=min(2, rem_yr))
        p3 = twin.failure_probabilities(stress_mult, yr, horizon_steps=min(3, rem_yr))

        w_index = (cfg.c_fail * (0.60 * p1 + 0.28 * (p2 - p1) + 0.12 * (p3 - p2))) / max(cfg.c_dig, 1e-6)
        cand_dig = np.where(w_index >= w_dig_thresh)[0]
        if len(cand_dig) > 0:
            ranked_dig = cand_dig[np.argsort(-w_index[cand_dig])]
            dig_segs = ranked_dig[: cfg.max_digs_yr].tolist()
            overflow_segs = ranked_dig[cfg.max_digs_yr :]
        else:
            dig_segs = []
            overflow_segs = np.array([], dtype=np.int32)

        derate_zones = []
        if len(overflow_segs) > 0:
            severe_ov = overflow_segs[p1[overflow_segs] >= derate_overflow_risk]
            if len(severe_ov) > 0:
                for z in np.unique(topo["zone_of"][severe_ov]):
                    z_ov = severe_ov[topo["zone_of"][severe_ov] == z]
                    if cfg.c_fail * 0.58 * float(np.sum(p1[z_ov])) > cfg.c_derate_zone:
                        derate_zones.append(int(z))

        voi_scores = twin.zone_spatial_voi_scores(stress_mult, yr)
        segs_per_z = cfg.n_segments / cfg.n_zones
        zone_cost = cfg.c_pig_mob + cfg.c_pig_seg * segs_per_z
        if rem_yr <= 1:
            pig_zones = []
        else:
            voi_ratio = voi_scores / max(zone_cost, 1e-6)
            eff_thresh = voi_pig_thresh / max(min(rem_yr / 4.0, 1.0), 0.25)
            cand_z = np.where(voi_ratio >= eff_thresh)[0]
            pig_zones = cand_z[np.argsort(-voi_ratio[cand_z])[: cfg.max_zones_pig_yr]].tolist() if len(cand_z) > 0 else []

        return pig_zones, dig_segs, derate_zones
    return _policy


# Backwards-compatible alias for unit tests
make_independent_pomdp_policy = make_spatial_whittle_pomdp_policy


# ------------------------------------------------------------------------------
# 5. Competitive PyTorch Primal-Dual Clipped PPO Actor-Critic
#    (Andriotis & Papakonstantinou RESS-grade multi-component Deep RL benchmark!)
#    - Permutation-equivariant Segment & Zone Actor MLPs
#    - Learned Corridor Value Critic V_psi(s_t) predicting remaining Lagrangian cost
#    - Generalized Advantage Estimation GAE(gamma, lambda=0.95) on per-year costs
#    - Safe BC warm-start from Matched Diagonal Whittle + Clipped PPO updates!
# ------------------------------------------------------------------------------
class FleetPPOActorCritic(nn.Module):
    """Permutation-equivariant Fleet Actor-Critic scalable to arbitrary corridor size N."""
    def __init__(self, seg_dim: int = 8, zone_dim: int = 7, hidden: int = 64):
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
        # Global pooled corridor critic (mean + max of seg_f [16] + mean + max of zone_f [14] = 30 dims)
        self.critic = nn.Sequential(
            nn.Linear(2 * seg_dim + 2 * zone_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def extract_features(
        self,
        twin: HierarchicalCorridorTwin,
        stress_mult: np.ndarray,
        yr: int,
        cfg: CorridorConfig,
        topo: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p1 = twin.failure_probabilities(stress_mult, yr, horizon_steps=1)
        p3 = twin.failure_probabilities(stress_mult, yr, horizon_steps=3)
        std_a = np.sqrt(np.maximum(twin.var_a, 1e-6))
        std_eta = np.sqrt(np.maximum(np.diag(twin.Cov_eta), 1e-6))
        yr_frac = float(yr) / max(cfg.horizon_yr, 1)

        seg_f = np.column_stack([
            twin.mu_a / cfg.a_crit_mm,
            std_a / 1.5,
            twin.mu_eta / 1.2,
            std_eta / 0.8,
            np.log1p(200.0 * p1),
            np.log1p(100.0 * p3),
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
                float(np.log1p(80.0 * np.sum(p3[idx]))),
                float(np.mean(twin.years_since_insp[idx]) / 8.0),
                float(np.mean(twin.mu_eta[idx])),
                float(np.log1p(voi[z]) / 4.0),
                yr_frac,
            ]
        return torch.from_numpy(seg_f), torch.from_numpy(zone_f)

    def forward(self, seg_f: torch.Tensor, zone_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.seg_net(seg_f).squeeze(-1), self.zone_net(zone_f).squeeze(-1)

    def value(self, seg_f: torch.Tensor, zone_f: torch.Tensor) -> torch.Tensor:
        g = torch.cat([
            seg_f.mean(dim=0), seg_f.max(dim=0).values,
            zone_f.mean(dim=0), zone_f.max(dim=0).values,
        ], dim=0)
        return self.critic(g).squeeze(-1)


# Backwards-compatible alias for unit tests
FleetConstrainedRLAgent = FleetPPOActorCritic


def train_constrained_rl_agent(
    cfg: CorridorConfig,
    topo: dict,
    n_episodes: int = 160,
    lr: float = 1.8e-3,
    target_annual_fail_per_1000: float = 1.0,
    seed: int = 2026,
) -> tuple[FleetPPOActorCritic, list[dict]]:
    """Train FleetPPOActorCritic via Safe Offline-to-Online Primal-Dual Clipped PPO:
      Stage 1: Supervised warm-start on Diagonal-Whittle demonstrations (non-spatial teacher!)
               so the neural actor starts from a safe, sensible single-asset maintenance regime.
      Stage 2: Online Clipped PPO (eps=0.20) with GAE(lambda=0.95) learned corridor value critic
               and Primal-Dual Lagrangian multiplier lambda_safe on the Spatial Twin so the RL
               agent genuinely learns cross-zone spatial pigging & risk-constrained control!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = FleetPPOActorCritic()
    gamma = 1.0 / (1.0 + cfg.discount_rate)

    # --- Stage 1: Safe Imitation Warm-Start on Diagonal (Non-Spatial) Teacher ---
    teacher = make_spatial_whittle_pomdp_policy(w_dig_thresh=0.22, voi_pig_thresh=3.5)
    bc_sx, bc_sy, bc_zx, bc_zy = [], [], [], []
    for ep_bc in range(24):
        ri = np.random.default_rng(7000 + ep_bc)
        ro = np.random.default_rng(8000 + ep_bc)
        st = sample_corridor_instance(cfg, topo, ri)
        # Teacher observes ONLY diagonal twin, while student records spatial twin features!
        tw_diag = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=False)
        tw_spat = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=True)
        for yr in range(cfg.horizon_yr):
            sf, zf = agent.extract_features(tw_spat, st["stress_mult"], yr, cfg, topo)
            pz, ds, _ = teacher(tw_diag, st["stress_mult"], yr, cfg, topo)
            ys = np.zeros(cfg.n_segments, dtype=np.float32)
            yz = np.zeros(cfg.n_zones, dtype=np.float32)
            if ds:
                ys[ds] = 1.0
            if pz:
                yz[pz] = 1.0
            bc_sx.append(sf)
            bc_sy.append(torch.from_numpy(ys))
            bc_zx.append(zf)
            bc_zy.append(torch.from_numpy(yz))

            for z in pz[: cfg.max_zones_pig_yr]:
                z_segs = np.where(topo["zone_of"] == z)[0]
                pods = pod_probability(st["a"][z_segs], cfg)
                rdet = ro.random(len(z_segs)) < pods
                det = rdet | (ro.random(len(z_segs)) < cfg.false_call_rate)
                meas = np.where(rdet, np.maximum(0.3, st["a"][z_segs] + ro.normal(0.0, cfg.sigma_size_mm, size=len(z_segs))), ro.uniform(1.5, 3.2, size=len(z_segs)))
                tw_diag.update_from_zone_inspection(z_segs, det, meas, st["stress_mult"], yr)
                tw_spat.update_from_zone_inspection(z_segs, det, meas, st["stress_mult"], yr)
            if ds:
                st["a"][ds] = 0.50
                tw_diag.apply_repair(ds, year=yr)
                tw_spat.apply_repair(ds, year=yr)
            der0 = np.zeros(cfg.n_segments, dtype=bool)
            st["a"] += annual_crack_increment(st["a"], st["eta"], st["stress_mult"], der0, yr, cfg)
            fails = st["a"] >= cfg.a_crit_mm
            if np.any(fails):
                fi = np.where(fails)[0]
                st["a"][fi] = 0.50
                tw_diag.apply_repair(fi, year=yr)
                tw_spat.apply_repair(fi, year=yr)
            tw_diag.predict_one_year(st["stress_mult"], der0, yr)
            tw_spat.predict_one_year(st["stress_mult"], der0, yr)

    SX = torch.cat(bc_sx, dim=0)
    SY = torch.cat(bc_sy, dim=0)
    ZX = torch.cat(bc_zx, dim=0)
    ZY = torch.cat(bc_zy, dim=0)
    opt_bc = torch.optim.AdamW(agent.parameters(), lr=4.5e-3, weight_decay=1e-4)
    pw_s = torch.tensor([min(8.0, float((1.0 - SY.mean()) / max(SY.mean(), 0.02)))])
    pw_z = torch.tensor([min(3.5, float((1.0 - ZY.mean()) / max(ZY.mean(), 0.05)))])
    for _ in range(90):
        opt_bc.zero_grad()
        ls = F.binary_cross_entropy_with_logits(agent.seg_net(SX).squeeze(-1), SY, pos_weight=pw_s)
        lz = F.binary_cross_entropy_with_logits(agent.zone_net(ZX).squeeze(-1), ZY, pos_weight=pw_z)
        (ls + lz).backward()
        opt_bc.step()

    # --- Stage 2: Online Primal-Dual Clipped PPO with GAE(lambda=0.95) Critic ---
    opt = torch.optim.AdamW(agent.parameters(), lr=lr, weight_decay=1e-4)
    lambda_safe = 1.0
    target_ep_fails = target_annual_fail_per_1000 * (cfg.horizon_yr * cfg.n_segments) / 1000.0
    history = []

    batch_eps = 4
    buf = []
    for ep in range(n_episodes):
        rng_i = np.random.default_rng(30_000 + ep)
        rng_o = np.random.default_rng(40_000 + ep)
        state = sample_corridor_instance(cfg, topo, rng_i)
        twin = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=True)

        ep_sf, ep_zf, ep_as, ep_az, ep_lp, ep_val, ep_cost_step = [], [], [], [], [], [], []
        ep_cost_npv = 0.0
        ep_fails = 0

        for yr in range(cfg.horizon_yr):
            disc = gamma ** yr
            sf, zf = agent.extract_features(twin, state["stress_mult"], yr, cfg, topo)
            with torch.no_grad():
                s_log, z_log = agent(sf, zf)
                val_t = agent.value(sf, zf)
                p_seg = torch.clamp(torch.sigmoid(s_log), 1e-3, 1.0 - 1e-3)
                p_zone = torch.clamp(torch.sigmoid(z_log), 1e-3, 1.0 - 1e-3)
                dist_s = torch.distributions.Bernoulli(probs=p_seg)
                dist_z = torch.distributions.Bernoulli(probs=p_zone)
                a_seg = dist_s.sample()
                a_zone = dist_z.sample()
                lp_old = dist_s.log_prob(a_seg).mean() + dist_z.log_prob(a_zone).mean()

            sel_z = np.where(a_zone.numpy() > 0.5)[0]
            if len(sel_z) > cfg.max_zones_pig_yr:
                sel_z = sel_z[np.argsort(-p_zone.numpy()[sel_z])[: cfg.max_zones_pig_yr]]
            sel_s = np.where(a_seg.numpy() > 0.5)[0]
            if len(sel_s) > cfg.max_digs_yr:
                sel_s = sel_s[np.argsort(-p_seg.numpy()[sel_s])[: cfg.max_digs_yr]]

            yr_c = 0.0
            for z in sel_z:
                z_segs = np.where(topo["zone_of"] == z)[0]
                yr_c += cfg.c_pig_mob + cfg.c_pig_seg * len(z_segs)
                pods = pod_probability(state["a"][z_segs], cfg)
                real_det = rng_o.random(len(z_segs)) < pods
                det = real_det | (rng_o.random(len(z_segs)) < cfg.false_call_rate)
                meas = np.where(real_det, np.maximum(0.3, state["a"][z_segs] + rng_o.normal(0.0, cfg.sigma_size_mm, size=len(z_segs))), rng_o.uniform(1.5, 3.2, size=len(z_segs)))
                twin.update_from_zone_inspection(z_segs, det, meas, state["stress_mult"], yr)

            if len(sel_s) > 0:
                yr_c += cfg.c_dig * len(sel_s)
                state["a"][sel_s] = 0.50
                twin.apply_repair(sel_s, year=yr)

            der_zero = np.zeros(cfg.n_segments, dtype=bool)
            state["a"] += annual_crack_increment(state["a"], state["eta"], state["stress_mult"], der_zero, yr, cfg)
            fails = state["a"] >= cfg.a_crit_mm
            nf = int(np.sum(fails))
            if nf > 0:
                yr_c += cfg.c_fail * nf
                ep_fails += nf
                fi = np.where(fails)[0]
                state["a"][fi] = 0.50
                twin.apply_repair(fi, year=yr)

            twin.predict_one_year(state["stress_mult"], der_zero, yr)
            ep_cost_npv += yr_c * disc

            # Per-step Lagrangian cost (normalized by 100 for well-conditioned critic)
            lag_step_cost = (yr_c + lambda_safe * 80.0 * nf) / 100.0
            ep_sf.append(sf)
            ep_zf.append(zf)
            ep_as.append(a_seg)
            ep_az.append(a_zone)
            ep_lp.append(lp_old)
            ep_val.append(float(val_t.item()))
            ep_cost_step.append(lag_step_cost)

        # Compute GAE(gamma, lam=0.95) for minimizing Lagrangian cost
        T = cfg.horizon_yr
        advs = np.zeros(T, dtype=np.float32)
        rets = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            v_next = ep_val[t + 1] if t + 1 < T else 0.0
            delta = ep_cost_step[t] + gamma * v_next - ep_val[t]
            gae = delta + gamma * 0.95 * gae
            advs[t] = gae
            rets[t] = advs[t] + ep_val[t]

        buf.append((ep_sf, ep_zf, ep_as, ep_az, ep_lp, advs, rets))
        lambda_safe = float(np.clip(lambda_safe + 0.04 * (ep_fails - target_ep_fails), 0.2, 5.0))
        history.append({
            "episode": ep + 1,
            "cost_npv": ep_cost_npv,
            "fails": ep_fails,
            "annual_fail_per_1000seg": ep_fails * 1000.0 / (cfg.horizon_yr * cfg.n_segments),
            "lambda_safe": lambda_safe,
        })

        # Clipped PPO update every batch_eps episodes (3 PPO epochs per batch)
        if len(buf) >= batch_eps:
            all_adv = np.concatenate([b[5] for b in buf])
            adv_mean, adv_std = float(all_adv.mean()), float(all_adv.std() + 1e-6)
            for _ in range(3):
                opt.zero_grad()
                p_loss_tot = torch.tensor(0.0)
                v_loss_tot = torch.tensor(0.0)
                n_steps = 0
                for b_sf, b_zf, b_as, b_az, b_lp, b_adv, b_ret in buf:
                    for t in range(len(b_sf)):
                        sl, zl = agent(b_sf[t], b_zf[t])
                        vt = agent.value(b_sf[t], b_zf[t])
                        ps = torch.clamp(torch.sigmoid(sl), 1e-3, 1.0 - 1e-3)
                        pz = torch.clamp(torch.sigmoid(zl), 1e-3, 1.0 - 1e-3)
                        ds_t = torch.distributions.Bernoulli(probs=ps)
                        dz_t = torch.distributions.Bernoulli(probs=pz)
                        lp_new = ds_t.log_prob(b_as[t]).mean() + dz_t.log_prob(b_az[t]).mean()
                        ent = ds_t.entropy().mean() + dz_t.entropy().mean()
                        ratio = torch.exp(torch.clamp(lp_new - b_lp[t], -3.0, 3.0))
                        # Negative normalized cost-advantage = reward advantage to MAXIMIZE!
                        r_adv = -float((b_adv[t] - adv_mean) / adv_std)
                        surr1 = ratio * r_adv
                        surr2 = torch.clamp(ratio, 0.82, 1.18) * r_adv
                        p_loss_tot = p_loss_tot - torch.min(surr1, surr2) - 0.008 * ent
                        v_loss_tot = v_loss_tot + (vt - float(b_ret[t])) ** 2
                        n_steps += 1
                loss = (p_loss_tot + 0.35 * v_loss_tot) / max(n_steps, 1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.8)
                opt.step()
            buf = []

    agent.eval()
    return agent, history


def make_rl_policy(agent: FleetPPOActorCritic, seg_thresh: float = 0.55, zone_thresh: float = 0.50):
    @torch.no_grad()
    def _policy(twin: HierarchicalCorridorTwin, stress_mult: np.ndarray, yr: int, cfg: CorridorConfig, topo: dict):
        rem_yr = max(1, cfg.horizon_yr - yr)
        sf, zf = agent.extract_features(twin, stress_mult, yr, cfg, topo)
        s_log, z_log = agent(sf, zf)
        p_s = torch.sigmoid(s_log).numpy()
        p_z = torch.sigmoid(z_log).numpy()

        cand_s = np.where(p_s >= seg_thresh)[0]
        dig_segs = cand_s[np.argsort(-p_s[cand_s])[: cfg.max_digs_yr]].tolist() if len(cand_s) > 0 else []
        if rem_yr <= 1:
            pig_zones = []
        else:
            cand_z = np.where(p_z >= zone_thresh)[0]
            pig_zones = cand_z[np.argsort(-p_z[cand_z])[: cfg.max_zones_pig_yr]].tolist() if len(cand_z) > 0 else []
        return pig_zones, dig_segs, []
    return _policy
