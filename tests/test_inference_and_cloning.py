"""End-to-end tests for OracleBudgetCounter, all 9 solver arms, Crucial Cloning, and 1D theorem."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from neural_metadynamics.envs import (
    make_geometric_twins_fixture,
    make_nested_s_corridor,
)
from neural_metadynamics.eval import run_crucial_cloning_trial
from neural_metadynamics.eval.diagnostics import HaarOrthogonalEnergyWrapper
from neural_metadynamics.inference import (
    ALL_SOLVER_ARMS,
    BudgetExceededError,
    InstrumentedEnergyOracle,
    OracleBudgetCounter,
    SolverConfig,
    run_solver,
)
from neural_metadynamics.inference.gp_plasticity import golden_ratio_seed_rule
from neural_metadynamics.model import AnalyticControlEnergy


def test_theorem1_1d_nonlocal_barrier_threshold() -> None:
    """Verify exact 1D theorem: E_b(u) = (kappa/2) u^2 exp(-u^2/b^2) requires sigma/b > 0.3959 at alpha=1.5."""
    kappa, b, alpha = 2.5, 0.30, 1.5
    u = np.linspace(1e-5, b, 2000)

    def modified_deriv(sigma: float) -> np.ndarray:
        de = kappa * u * (1.0 - (u / b) ** 2) * np.exp(-((u / b) ** 2))
        dv = -alpha * kappa * u * np.exp(-0.5 * (u / sigma) ** 2)
        return de + dv

    # Below threshold (sigma = 0.35 b): derivative turns POSITIVE before barrier -> spurious interior minimum!
    d_below = modified_deriv(0.35 * b)
    assert np.max(d_below) > 0.0
    # Above threshold (sigma = 0.42 b): derivative strictly NEGATIVE across (0, b] -> barrier eliminated!
    d_above = modified_deriv(0.42 * b)
    assert np.max(d_above) < 0.0

    # Verify exact critical ratio via transcendental equation exp(D - 1) / D = alpha
    d_lo, d_hi = 1.0, 10.0
    for _ in range(80):
        mid = 0.5 * (d_lo + d_hi)
        if math.exp(mid - 1.0) / mid < alpha:
            d_lo = mid
        else:
            d_hi = mid
    sigma_over_b = 1.0 / math.sqrt(2.0 * (0.5 * (d_lo + d_hi) + 1.0))
    assert sigma_over_b == pytest.approx(0.3959, abs=5e-4)


def test_budget_counter_admission_control() -> None:
    budget = OracleBudgetCounter(max_work=10.0, hvp_weight=2.0)
    assert budget.can_afford(energy=4, gradient=4, hvp=1)
    budget.charge(energy=4, gradient=4, hvp=1)
    assert budget.remaining_work() == pytest.approx(0.0)
    assert not budget.can_afford(energy=1)
    with pytest.raises(BudgetExceededError):
        budget.charge(energy=1, strict=True)


def test_all_nine_solver_arms_respect_budget() -> None:
    from neural_metadynamics.inference.gp_plasticity import golden_ratio_seed_rule
    from neural_metadynamics.model import BarrierGeometryNet

    twin_a, _ = make_geometric_twins_fixture()
    energy = AnalyticControlEnergy(compact_support_radius=0.18, robot_radius=0.025).eval()
    bnet = BarrierGeometryNet(num_radii=len(SolverConfig().probe_radii), hidden=32, rank=2).eval()
    obs = torch.tensor(twin_a.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)
    max_work = 180.0

    for arm in ALL_SOLVER_ARMS:
        budget = OracleBudgetCounter(max_work=max_work)
        oracle = InstrumentedEnergyOracle(energy, obs, mask, budget)
        z0 = torch.zeros((1, 8, 2), dtype=torch.float32)
        cfg = SolverConfig(gp_rule=golden_ratio_seed_rule()) if arm == "evolved_nmd" else SolverConfig()
        res = run_solver(arm, twin_a, oracle, z0, cfg=cfg, barrier_net=bnet, seed=7, max_steps=100)
        assert res.ledger.scalar_work(budget.hvp_weight) <= max_work + 1e-6


def test_crucial_cloning_trial_runs_cleanly() -> None:
    energy = AnalyticControlEnergy(compact_support_radius=0.18, robot_radius=0.025).eval()

    # 1. Non-vacuous intervention-crossing & return-eligible check on nested_s_corridor[4]
    #    (under pure coordinate-free Lanczos+random probing, q_before vs q_after at intervention!)
    nested_cross = make_nested_s_corridor(np.random.default_rng(4), 4, 4, "test", ood=False)
    trial_cross = run_crucial_cloning_trial(
        nested_cross, energy, k_waypoints=8, total_work=400.0, min_remaining_work=48.0,
        post_work_horizon=48.0, max_prefix_steps=80, max_post_steps=40, quench_evals=512, seed=5,
    )
    assert trial_cross.origin_converged is True
    assert trial_cross.reached_crossing is True
    assert trial_cross.return_eligible is True
    assert trial_cross.crossing_step is not None
    assert set(trial_cross.branches.keys()) == {
        "erase", "keep", "constant", "sham", "sham_local", "tabu", "adaptive", "fisher_adaptive"
    }

    # 2. A/A clone determinism gate (G1): identical seed produces bit-identical crossing & all 8 branches
    trial_aa = run_crucial_cloning_trial(
        nested_cross, energy, k_waypoints=8, total_work=400.0, min_remaining_work=48.0,
        post_work_horizon=48.0, max_prefix_steps=80, max_post_steps=40, quench_evals=512, seed=5,
    )
    assert trial_aa.reached_crossing == trial_cross.reached_crossing
    assert trial_aa.return_eligible == trial_cross.return_eligible
    assert trial_aa.crossing_step == trial_cross.crossing_step
    assert trial_aa.prefix_state_sha256 == trial_cross.prefix_state_sha256
    for key in trial_cross.branches:
        assert trial_aa.branches[key] == trial_cross.branches[key]


def test_pipeline_root_clustering_aggregates_twins() -> None:
    from neural_metadynamics.data.generate import generate_scene_panel
    from neural_metadynamics.pipeline import _cluster_paired_deltas_by_root

    scenes = generate_scene_panel(
        ("u_trap_rotated", "nested_s_corridor", "geometric_twins"),
        2,
        split="test_ood",
        seed=99,
        ood=True,
    )
    # 2 u_trap + 2 nested + 4 twin members (2 twin roots) = 8 scenes -> 6 independent roots!
    assert len(scenes) == 8
    col = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(len(scenes))], dtype=np.float64)
    deltas, strata = _cluster_paired_deltas_by_root(scenes, [col])
    assert deltas.shape == (6, 1)
    assert strata.tolist() == [0, 2, 4, 6]


def test_haar_wrapper_forwards_canonical_robot_radius() -> None:
    twin_a, _ = make_geometric_twins_fixture()
    base = AnalyticControlEnergy(compact_support_radius=0.18, robot_radius=0.025).eval()
    wrapped = HaarOrthogonalEnergyWrapper(base, dim=16, seed=77).eval()
    obs = torch.tensor(twin_a.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, twin_a.obstacles.shape[0]), dtype=torch.bool)
    z = torch.randn((1, 8, 2), dtype=torch.float32) * 0.2
    y = wrapped.to_optimizer_coords(z)
    _, _, sc = twin_a.canonical_frame()
    canon_r = twin_a.robot_radius * sc
    e_base = base(obs, mask, z, canonical_robot_radius=canon_r)
    e_wrap = wrapped(obs, mask, y, canonical_robot_radius=canon_r)
    assert torch.allclose(e_base, e_wrap, atol=1e-5)


def test_haar_orthogonal_wrapper_and_gp_rule() -> None:
    twin_a, _ = make_geometric_twins_fixture()
    base = AnalyticControlEnergy().eval()
    wrapped = HaarOrthogonalEnergyWrapper(base, dim=16, seed=123).eval()
    obs = torch.tensor(twin_a.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)
    z = torch.randn((1, 8, 2), dtype=torch.float32) * 0.25
    y = wrapped.to_optimizer_coords(z)
    assert torch.allclose(wrapped.to_physical_coords(y), z, atol=1e-5)
    assert torch.allclose(base(obs, mask, z), wrapped(obs, mask, y), atol=1e-5)

    rule = golden_ratio_seed_rule()
    amp, width, life = rule.predict(1.0, 0.5, 2.0, 1.0, 0.8)
    assert 0.15 <= amp <= 4.5
    assert 0.04 <= width <= 0.70
    assert 4.0 <= life <= 128.0
    assert "barrier_h" in rule.pretty_print()
