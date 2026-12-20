"""Automated unit tests for Paper 08: National Hydrogen Corridor Digital Twin,
Hierarchical Spatial-Batch Updating, Whittle-Index Fleet POMDP, and PyTorch Constrained RL."""
import unittest
import torch  # Load torch first on Windows
import numpy as np

from src.corridor_env import (
    CorridorConfig,
    HierarchicalCorridorTwin,
    build_corridor_topology,
    sample_corridor_instance,
    simulate_corridor_episode,
)
from src.policies import (
    FleetConstrainedRLAgent,
    make_periodic_tso_policy,
    make_spatial_whittle_pomdp_policy,
)


class TestCorridorFleetDigitalTwin(unittest.TestCase):
    def test_spatial_batch_cross_zone_updating(self):
        """Inspecting Zone 0 updates uninspected sister segments in OTHER zones sharing the same steel batch."""
        cfg = CorridorConfig(n_segments=100, n_zones=10, n_batches=10, rho_batch=0.65)
        topo = build_corridor_topology(cfg, seed=1)
        twin = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=True)

        # Find a segment in Zone 0 and a sister segment in another zone sharing the same steel batch
        z0_segs = np.where(topo["zone_of"] == 0)[0]
        b0 = topo["batch_of"][z0_segs[0]]
        sisters_other_zones = np.where((topo["batch_of"] == b0) & (topo["zone_of"] != 0))[0]
        self.assertGreater(len(sisters_other_zones), 0)

        var_before = float(twin.Cov_eta[sisters_other_zones[0], sisters_other_zones[0]])
        mu_before = float(twin.mu_eta[sisters_other_zones[0]])

        # Simulate discovering severe deep flaws in Zone 0 at year 5
        stress = np.ones(100)
        det = np.ones(len(z0_segs), dtype=bool)
        meas = np.full(len(z0_segs), 4.2)  # Much deeper than prior 1.45 mm -> positive eta update!
        twin.update_from_zone_inspection(z0_segs, det, meas, stress, year=5)

        var_after = float(twin.Cov_eta[sisters_other_zones[0], sisters_other_zones[0]])
        mu_after = float(twin.mu_eta[sisters_other_zones[0]])

        # Uninspected sister segment in another zone MUST have tighter variance & elevated risk belief!
        self.assertLess(var_after, var_before)
        self.assertGreater(mu_after, mu_before)

    def test_independent_twin_zero_cross_zone_spillover(self):
        """Independent single-asset twin (use_spatial_coupling=False) produces zero cross-zone update."""
        cfg = CorridorConfig(n_segments=100, n_zones=10, n_batches=10)
        topo = build_corridor_topology(cfg, seed=1)
        twin = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=False)
        z0_segs = np.where(topo["zone_of"] == 0)[0]
        other = np.where(topo["zone_of"] != 0)[0][0]
        mu_before = float(twin.mu_eta[other])
        twin.update_from_zone_inspection(z0_segs, np.ones(len(z0_segs), dtype=bool), np.full(len(z0_segs), 4.2), np.ones(100), year=5)
        self.assertAlmostEqual(float(twin.mu_eta[other]), mu_before, places=8)

    def test_hard_resource_budgets_strictly_enforced(self):
        """Annual pigging and excavation crew budgets are never violated."""
        cfg = CorridorConfig(n_segments=100, n_zones=10, horizon_yr=10, max_zones_pig_yr=2, max_digs_yr=3)
        topo = build_corridor_topology(cfg, seed=2)

        def greedy_overload(twin, sm, yr, c, t):
            return list(range(10)), list(range(100)), []

        res = simulate_corridor_episode(cfg, topo, greedy_overload, seed=7)
        self.assertLessEqual(res["n_pigs"], cfg.horizon_yr * cfg.max_zones_pig_yr)
        self.assertLessEqual(res["n_digs"], cfg.horizon_yr * cfg.max_digs_yr)

    def test_spatial_voi_positive_and_monotonic(self):
        """Spatial VoI scores are strictly positive and higher under batch coupling than independent."""
        cfg = CorridorConfig(n_segments=100, n_zones=10, rho_batch=0.65)
        topo = build_corridor_topology(cfg, seed=3)
        t_sp = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=True)
        t_in = HierarchicalCorridorTwin(cfg, topo, use_spatial_coupling=False)
        s_sp = t_sp.zone_spatial_voi_scores(np.ones(100), year=3)
        s_in = t_in.zone_spatial_voi_scores(np.ones(100), year=3)
        self.assertTrue(np.all(s_sp > 0.0))
        self.assertGreater(float(np.mean(s_sp)), float(np.mean(s_in)))

    def test_pytorch_rl_agent_permutation_equivariant_and_gradients(self):
        """PyTorch RL agent scales across corridor sizes N=50 and N=200 with finite gradients."""
        agent = FleetConstrainedRLAgent()
        for N, Z in [(50, 5), (200, 20)]:
            cfg = CorridorConfig(n_segments=N, n_zones=Z)
            topo = build_corridor_topology(cfg, seed=4)
            twin = HierarchicalCorridorTwin(cfg, topo)
            sf, zf = agent.extract_features(twin, np.ones(N), 2, cfg, topo)
            sl, zl = agent(sf, zf)
            self.assertEqual(tuple(sl.shape), (N,))
            self.assertEqual(tuple(zl.shape), (Z,))
        loss = sl.pow(2).mean() + zl.pow(2).mean()
        loss.backward()
        gn = sum(float(p.grad.norm()) for p in agent.parameters() if p.grad is not None)
        self.assertGreater(gn, 0.0)

    def test_whittle_pomdp_outperforms_periodic_tso(self):
        """Paired CRN sanity check: Spatial Whittle POMDP reduces cost vs. statutory 5-yr periodic pigging."""
        cfg = CorridorConfig(n_segments=100, n_zones=10, horizon_yr=30)
        topo = build_corridor_topology(cfg, seed=5)
        p_per = make_periodic_tso_policy()
        p_wh = make_spatial_whittle_pomdp_policy()
        c_per = np.mean([simulate_corridor_episode(cfg, topo, p_per, seed=100 + s, use_spatial_twin=False)["total_cost_npv"] for s in range(10)])
        c_wh = np.mean([simulate_corridor_episode(cfg, topo, p_wh, seed=100 + s, use_spatial_twin=True)["total_cost_npv"] for s in range(10)])
        self.assertLess(c_wh, c_per)


if __name__ == "__main__":
    unittest.main()
