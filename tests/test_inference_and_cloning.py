"""End-to-end tests for OracleBudgetCounter, all 9 solver arms, Crucial Cloning, and 1D theorem."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from neural_metadynamics.envs import make_geometric_twins_fixture, make_nested_s_corridor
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
    bnet = BarrierGeometryNet(num_radii=4, hidden=32, rank=2).eval()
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
    rng = np.random.default_rng(12)
    scene = make_nested_s_corridor(rng, 0, 0, "test", ood=False)
    energy = AnalyticControlEnergy(compact_support_radius=0.18, robot_radius=0.025).eval()
    trial = run_crucial_cloning_trial(
        scene, energy, k_waypoints=8, total_work=300.0, min_remaining_work=32.0,
        max_prefix_steps=60, max_post_steps=40, quench_evals=48, seed=5,
    )
    assert trial.scene_id == 0
    if trial.reached_crossing:
        assert set(trial.branches.keys()) == {"keep", "erase", "sham", "sham_local", "tabu"}
    # A/A clone determinism gate (G1): identical seed produces identical trial & state hashes
    trial_aa = run_crucial_cloning_trial(
        scene, energy, k_waypoints=8, total_work=300.0, min_remaining_work=32.0,
        max_prefix_steps=60, max_post_steps=40, quench_evals=48, seed=5,
    )
    assert trial_aa.reached_crossing == trial.reached_crossing
    assert trial_aa.return_eligible == trial.return_eligible
    assert trial_aa.crossing_step == trial.crossing_step
    assert trial_aa.prefix_state_sha256 == trial.prefix_state_sha256
    for key in trial.branches:
        assert trial_aa.branches[key] == trial.branches[key]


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
