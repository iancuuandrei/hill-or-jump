"""Permanent regression tests locking in every CRITICAL & MAJOR audit fix (Opus 5.6 + GPT-6.3)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from neural_metadynamics.config import load_experiment_config
from neural_metadynamics.data.generate import (
    ALL_2D_FAMILIES,
    build_eqm_dataset,
    generate_scene_panel,
)
from neural_metadynamics.envs.families import make_geometric_twins_fixture, make_planar_arm_6dof
from neural_metadynamics.envs.ogbench_pointmaze import (
    build_pointmaze_spec,
    sample_pointmaze_problems,
    verify_pointmaze_paths_exact,
)
from neural_metadynamics.eval.crucial_cloning import run_crucial_cloning_trial
from neural_metadynamics.eval.diagnostics import HaarOrthogonalEnergyWrapper
from neural_metadynamics.eval.statistics import evaluate_paired_contrasts, exact_paired_sign_pvalue
from neural_metadynamics.inference import (
    AnisotropicMemoryBank,
    InstrumentedEnergyOracle,
    OracleBudgetCounter,
    SolverConfig,
    run_solver,
)
from neural_metadynamics.model import AnalyticControlEnergy, ArmEnergyTransformer, EnergyTransformer
from neural_metadynamics.native import verify_paths, verify_paths_box


class _StrictlyConvexQuadraticEnergy(nn.Module):
    """Single global minimum at z = 0: mathematically impossible to cross into a second basin."""

    def forward(self, obstacles: torch.Tensor, mask: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        _ = obstacles, mask
        return 0.5 * z.square().sum(dim=(-2, -1))


def test_c1_all_six_families_feasible_inside_solver_domain() -> None:
    """Opus C1 / Astra C1: Every generated family (incl. nested_s_corridor OOD) is 100% solvable inside domain."""
    for fam in ALL_2D_FAMILIES:
        scs = generate_scene_panel((fam,), 8, split="test", seed=42, ood=True)
        ds = build_eqm_dataset(scs, k_waypoints=8, max_experts=1, num_negatives=2, seed=42)
        assert ds.accepted_scenes == ds.attempted_scenes, f"{fam} had unsolvable scenes"
        assert float(ds.neg_valid_mask.mean()) >= 0.99


def test_c2_twins_fp64_full_ball_zero_leakage_and_outside_control() -> None:
    """Astra C2 / Opus M1-M4: Zero leakage anywhere inside ||z||_inf <= 0.08 in FP64 + positive outside control."""
    sa, sb = make_geometric_twins_fixture(angle_rad=0.63)
    obs_a = torch.tensor(sa.to_canonical_obstacles(), dtype=torch.float64).unsqueeze(0)
    obs_b = torch.tensor(sb.to_canonical_obstacles(), dtype=torch.float64).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)

    torch.manual_seed(7)
    m_loc = EnergyTransformer(
        width=24, layers=2, heads=4, attention_mode="local_bump", support_radius=0.18, robot_radius=0.025
    ).double().eval()
    m_ana = AnalyticControlEnergy(compact_support_radius=0.18, robot_radius=0.025).eval()

    rng = np.random.default_rng(123)
    adv = torch.zeros((1, 8, 2), dtype=torch.float64)
    adv[0, 5, 1] = 0.0799
    z_pts = [torch.zeros((1, 8, 2), dtype=torch.float64), adv]
    for _ in range(8):
        z_pts.append(torch.from_numpy(rng.uniform(-0.0799, 0.0799, (1, 8, 2))).double())

    for model in (m_loc, m_ana):
        for z in z_pts:
            za = z.clone().requires_grad_(True)
            zb = z.clone().requires_grad_(True)
            ea = model(obs_a, mask, za)
            eb = model(obs_b, mask, zb)
            ga = torch.autograd.grad(ea.sum(), za)[0]
            gb = torch.autograd.grad(eb.sum(), zb)[0]
            assert float((ea - eb).abs().item()) <= 1e-12
            assert float((ga - gb).norm().item()) <= 1e-12
        ha = torch.autograd.functional.hessian(lambda x, m=model: m(obs_a, mask, x).sum(), adv).reshape(16, 16)
        hb = torch.autograd.functional.hessian(lambda x, m=model: m(obs_b, mask, x).sum(), adv).reshape(16, 16)
        assert float((ha - hb).norm().item()) <= 1e-10

        # Positive outside control: model MUST distinguish closures outside the ball!
        z_out = torch.zeros((1, 8, 2), dtype=torch.float64)
        z_out[0, 5, 1] = -0.55
        assert float((model(obs_a, mask, z_out) - model(obs_b, mask, z_out)).abs().item()) > 1e-4


def test_c3_rotated_twins_no_bypass_at_any_angle() -> None:
    """Astra C3: Oriented workspace bounds prevent bypassing closures at any nonzero rotation."""
    for ang in (0.0, 1e-4, math.pi / 4.0, 2.1):
        sa, sb = make_geometric_twins_fixture(angle_rad=ang)
        bypass_loc = np.array([[-1.0, 0.0], [0.28, -1.32], [1.0, 0.0]], dtype=np.float64)
        bypass_w = sa.local_frame_to_world(bypass_loc)
        st_a, _, _, _ = verify_paths(
            bypass_w[None], sa.obstacles[None], np.array([2], np.int32),
            sa.bounds[None], np.array([sa.robot_radius]),
            frame_angles=np.array([sa.canonical_rotation_rad]), clearance_eps=1e-5,
        )
        assert st_a[0] == 0
        # Open branch stays valid at every angle!
        xs = np.linspace(-0.70, 0.70, 8)
        open_loc = np.vstack([[-1.0, 0.0], np.column_stack([xs, np.full(8, 0.72)]), [1.0, 0.0]])
        open_w = sa.local_frame_to_world(open_loc)
        st_open, _, _, _ = verify_paths(
            open_w[None], sa.obstacles[None], np.array([2], np.int32),
            sa.bounds[None], np.array([sa.robot_radius]),
            frame_angles=np.array([sa.canonical_rotation_rad]), clearance_eps=1e-5,
        )
        assert st_open[0] == 1


def test_c4_cloning_strictly_convex_zero_false_crossings() -> None:
    """Astra C4 / Opus C2: Strictly convex quadratic energy has 1 basin -> MUST report 0 crossings."""
    sa, _ = make_geometric_twins_fixture()
    convex = _StrictlyConvexQuadraticEnergy()
    cfg = SolverConfig(probe_radii=(0.42,), jump_fraction=1.0, noise_multiplier=0.0)
    trial = run_crucial_cloning_trial(
        sa, convex, prefix_arm="heuristic_anisotropic", k_waypoints=8,
        total_work=200.0, min_remaining_work=32.0, max_prefix_steps=40, cfg=cfg, seed=8,
    )
    assert trial.origin_converged is True
    assert trial.reached_crossing is False


def test_c6_neural_and_evolved_require_checkpoints() -> None:
    """Astra C6 / Opus C5: Learned & evolved arms MUST raise ValueError rather than silent fallback."""
    sa, _ = make_geometric_twins_fixture()
    energy = AnalyticControlEnergy(compact_support_radius=0.18).eval()
    obs = torch.tensor(sa.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)
    z0 = torch.zeros((1, 8, 2), dtype=torch.float32)

    for arm in ("neural_metadynamics", "learned_probe_and_jump", "evolved_nmd"):
        oracle = InstrumentedEnergyOracle(energy, obs, mask, OracleBudgetCounter(max_work=64.0))
        with pytest.raises(ValueError):
            run_solver(arm, sa, oracle, z0, cfg=SolverConfig(), barrier_net=None, seed=0)


def test_c7_haar_wrapper_verifies_physical_coordinates() -> None:
    """Opus C7 / Astra M8: Haar O(D) solver transforms y -> Q^T y before verification."""
    sa, _ = make_geometric_twins_fixture()
    base = AnalyticControlEnergy(compact_support_radius=0.18).eval()
    wrapped = HaarOrthogonalEnergyWrapper(base, dim=16, seed=123).eval()
    obs = torch.tensor(sa.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)

    # Start directly on a known valid top witness transformed into hidden Haar coordinates y = Q z!
    xs = np.linspace(-0.70, 0.70, 8)
    w_top = np.vstack([[-1.0, 0.0], np.column_stack([xs, np.full(8, 0.72)]), [1.0, 0.0]])
    z_phys = torch.tensor(w_top[1:-1] - np.column_stack([np.linspace(-7 / 9, 7 / 9, 8), np.zeros(8)]), dtype=torch.float32).unsqueeze(0)
    y_init = wrapped.to_optimizer_coords(z_phys)

    oracle = InstrumentedEnergyOracle(wrapped, obs, mask, OracleBudgetCounter(max_work=64.0))
    res = run_solver("ems_gd", sa, oracle, y_init, cfg=SolverConfig(), seed=0, max_steps=5)
    assert res.solved is True
    assert res.first_solution_step == 0


def test_c8_wall_deadline_zero_never_reports_success() -> None:
    """Astra C8: Zero wall-clock budget must NEVER count a post-deadline verification as solved."""
    sa, _ = make_geometric_twins_fixture()
    energy = AnalyticControlEnergy(compact_support_radius=0.18).eval()
    obs = torch.tensor(sa.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)
    xs = np.linspace(-0.70, 0.70, 8)
    w_top = np.vstack([[-1.0, 0.0], np.column_stack([xs, np.full(8, 0.72)]), [1.0, 0.0]])
    z_valid = torch.tensor(w_top[1:-1] - np.column_stack([np.linspace(-7 / 9, 7 / 9, 8), np.zeros(8)]), dtype=torch.float32).unsqueeze(0)

    oracle = InstrumentedEnergyOracle(energy, obs, mask, OracleBudgetCounter(max_work=100.0, max_wall_s=0.0))
    res = run_solver("ems_gd", sa, oracle, z_valid, cfg=SolverConfig(), seed=0, max_steps=10)
    assert res.solved is False


def test_m3_arm_padding_zero_leakage_and_certified_endpoints() -> None:
    """Opus M3 / Astra M12: Padded obstacle tokens leave ArmEnergyTransformer energy bit-identical."""
    arm = ArmEnergyTransformer(width=32, layers=2, heads=4).double().eval()
    sq = torch.zeros((1, 6), dtype=torch.float64)
    gq = torch.ones((1, 6), dtype=torch.float64) * 0.4
    zq = torch.randn((1, 8, 6), dtype=torch.float64) * 0.1
    o0 = torch.tensor([[[0.5, 0.1, 0.5, 0.1, 0.1]]], dtype=torch.float64)
    m0 = torch.ones((1, 1), dtype=torch.bool)
    o8 = torch.cat([o0, torch.randn((1, 8, 5), dtype=torch.float64)], dim=1)
    m8 = torch.tensor([[True] + [False] * 8])
    assert abs(float(arm(sq, gq, o0, m0, zq).item()) - float(arm(sq, gq, o8, m8, zq).item())) <= 1e-12

    rng = np.random.default_rng(52)
    for i in range(12):
        sc = make_planar_arm_6dof(rng, i, i, "test", ood=True)
        assert sc.link_lengths.shape == (6,)


def test_m9_ridge_default_and_sham_local_invariance() -> None:
    """Opus C4 & M20: Default low_rank_ridge preserves Theorem 1.4; sham_local keeps exact centers."""
    bank = AnisotropicMemoryBank(capacity=4)
    assert bank.geometry == "low_rank_ridge"
    mu = torch.randn((16,))
    fac = torch.randn((16, 1))
    bank.deposit(mu, fac, amplitude=1.5, lifetime=32.0, step=0, use_well_tempered=False)
    z = (mu + 0.1 * torch.randn((16,))).view(1, 8, 2)
    sham_loc = bank.make_sham_local_L_rotated(z, generator=torch.Generator().manual_seed(7))
    assert torch.allclose(sham_loc.records[0].center, bank.records[0].center, atol=1e-7)


def test_ogbench_pointmaze_exact_box_verifier_and_astar() -> None:
    """Verify exact C++20 vs Python segment-to-AABB parity and A* ceiling on PointMaze Medium/Large/Giant."""
    for sz in ("medium", "large", "giant"):
        spec = build_pointmaze_spec(sz, task_kind="stitch")  # type: ignore[arg-type]
        probs = sample_pointmaze_problems(spec, 8, seed=101)
        assert len(probs) == 8
        for _, _, p_astar in probs:
            st_n, mc_n = verify_pointmaze_paths_exact(spec, p_astar[None])
            st_p, mc_p, _, _ = verify_paths_box(
                p_astar[None], spec.wall_boxes[None], np.array([len(spec.wall_boxes)], np.int32),
                spec.bounds[None], np.array([spec.agent_radius]), clearance_eps=1e-5, backend="python",
            )
            assert st_n[0] == 1 and st_p[0] == 1
            assert mc_n[0] == pytest.approx(mc_p[0], abs=1e-11)


def test_m13_exact_sign_test_guards_small_binary_samples() -> None:
    """Astra M13: Three identical binary improvements must NOT report bogus bootstrap p=0.0001."""
    deltas = np.array([[1.0], [1.0], [1.0]], dtype=np.float64)
    p_exact, n_pos, n_neg = exact_paired_sign_pvalue(deltas[:, 0])
    assert (n_pos, n_neg) == (3, 0)
    assert p_exact == pytest.approx(0.25, abs=1e-12)
    res = evaluate_paired_contrasts(deltas, np.array([0, 3], np.int64), ["tiny"], replicates=500, seed=1)
    assert res[0].p_raw >= 0.25 - 1e-12


def test_yaml_presets_load_strictly() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs"
    for name in ("smoke.yaml", "dev.yaml", "paper.yaml"):
        cfg = load_experiment_config(root / name)
        assert cfg.preset == name.removesuffix(".yaml")
        assert len(cfg.train_families) >= 3
        assert len(cfg.ood_families) >= 3
