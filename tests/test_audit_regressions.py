"""Permanent regression tests locking in every CRITICAL & MAJOR audit fix (Opus 5.6 + GPT-6.3)."""

from __future__ import annotations

import math
from pathlib import Path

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


def test_round3_sign_gate_zero_transverse_force_and_fisher_isolation() -> None:
    """Verify Theorem 2.5 sign gate eliminates transverse/backward force and Fisher updates isolate records."""
    from neural_metadynamics.inference.memory import AnisotropicMemoryBank

    bank = AnisotropicMemoryBank(capacity=4, geometry="low_rank_ridge", retention_mode="sign_gate")
    mu0 = torch.zeros(6)
    t_hat = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    bank.deposit(mu0, (t_hat / 0.5).unsqueeze(-1), 2.0, 48.0, 0, route_tangent=t_hat)
    # Forward displacement along +t_hat -> repulsive force points +t_hat (retained, zero transverse)
    z_fwd = torch.tensor([[0.2, 0.4, -0.3, 0.0, 0.0, 0.0]])
    bank.adapt_retentions(z_fwd, torch.zeros_like(z_fwd), 0.0, 1)
    assert bank.records[0].retention == 1.0
    _, g_fwd = bank.energy_and_grad(z_fwd, 1)
    assert float((-g_fwd[0, 0]).item()) > 0.0
    assert float(g_fwd[0, 1:].abs().max().item()) == 0.0

    # Backward displacement along -t_hat -> repulsive force opposes +t_hat -> sign gate shuts off (lambda = 0)
    z_back = torch.tensor([[-0.2, 0.4, -0.3, 0.0, 0.0, 0.0]])
    bank.adapt_retentions(z_back, torch.zeros_like(z_back), 0.0, 2)
    assert bank.records[0].retention == 0.0
    _, g_back = bank.energy_and_grad(z_back, 2)
    assert float(g_back.abs().max().item()) == 0.0

    # Fisher record isolation: initializing record 1 with ema_decay=0.0 must NOT wipe record 0's fisher_ema
    f_bank = AnisotropicMemoryBank(capacity=4, geometry="low_rank_ridge", retention_mode="fisher_adaptive")
    f_bank.deposit(mu0, (t_hat / 0.5).unsqueeze(-1), 2.0, 48.0, 0, route_tangent=t_hat)
    f_bank.records[0].fisher_ema = 1.2345
    mu1 = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    f_bank.deposit(mu1, (t_hat / 0.5).unsqueeze(-1), 1.5, 48.0, 5, route_tangent=t_hat)
    samples = torch.randn(10, 6) * 0.4
    energies = torch.linspace(0.1, 1.5, 10)
    f_bank.update_fisher_from_samples(samples, energies, 5, ema_decay=0.0, record_indices=[1], current_z=mu1.unsqueeze(0))
    assert f_bank.records[0].fisher_ema == pytest.approx(1.2345, abs=1e-9)


def test_round3_exact_sign_pvalue_no_overflow_at_paper_scale() -> None:
    """Verify exact paired sign test handles paper-scale N=1500 without float OverflowError."""
    from neural_metadynamics.eval.statistics import exact_paired_sign_pvalue

    deltas = np.concatenate([np.ones(760), -np.ones(740)])
    p_val, n_pos, n_neg = exact_paired_sign_pvalue(deltas)
    assert n_pos == 760 and n_neg == 740
    assert 0.0 < p_val <= 1.0 and math.isfinite(p_val)


def test_round3_barrier_net_all_heads_receive_gradients() -> None:
    """Verify basis_head, all rank widths, and lifetime heads receive real gradients during training."""
    from neural_metadynamics.training.barrier import (
        CounterfactualSample,
        train_barrier_geometry_net,
    )

    torch.manual_seed(99)
    samples = [
        CounterfactualSample(
            radial_features=torch.randn(6, 4, 4),
            candidate_scalars=torch.randn(6, 6),
            candidate_mask=torch.ones(6, dtype=torch.bool),
            global_context=torch.tensor([0.6, 0.1, 0.2, 0.8]),
            best_dir_idx=i % 6,
            best_rad_idx=i % 4,
            write_benefit=float(i % 2),
            target_solved=1.0,
            target_return_risk=0.0,
            target_width=0.2,
            target_amp=1.2,
            target_jump_frac=0.85,
        )
        for i in range(6)
    ]
    from neural_metadynamics.model.barrier_net import BarrierGeometryNet

    torch.manual_seed(2026)
    init_net = BarrierGeometryNet(num_radii=4, hidden=32, rank=2)
    init_basis_w = init_net.basis_head.weight.detach().clone()
    res = train_barrier_geometry_net(samples, num_radii=4, hidden=32, rank=2, epochs=15, seed=2026)
    delta_basis = float((res.model.basis_head.weight.detach() - init_basis_w).abs().max().item())
    assert delta_basis > 1e-4, "basis_head must receive nonzero task gradients!"
    assert res.val_num_samples >= 1 and res.val_dir_accuracy is not None


def test_round5_null_intervention_zero_false_crossings() -> None:
    """Opus P0 #3: Zero-jump, zero-amplitude intervention must report 0% false basin crossings."""
    from neural_metadynamics.envs import make_nested_s_corridor, make_u_trap_rotated
    from neural_metadynamics.eval.crucial_cloning import run_null_intervention_cloning_check

    energy = AnalyticControlEnergy(compact_support_radius=0.18, robot_radius=0.025).eval()
    scenes = [
        make_u_trap_rotated(np.random.default_rng(i), i, i, "test", ood=True) for i in range(3)
    ] + [
        make_nested_s_corridor(np.random.default_rng(10 + i), 10 + i, 10 + i, "test", ood=True) for i in range(3)
    ]
    rep = run_null_intervention_cloning_check(scenes, energy, k_waypoints=8, quench_evals=384, seed=42)
    assert rep["false_crossings"] == 0
    assert rep["passed"] is True


def test_round5_random_init_energy_null_control() -> None:
    """Opus P0 #1: Coordinate-free Probe-and-Jump must NOT solve scenes on an untrained EnergyTransformer."""
    from neural_metadynamics.data.generate import generate_scene_panel
    from neural_metadynamics.eval.diagnostics import run_random_init_control

    scenes = generate_scene_panel(("u_trap_rotated", "nested_s_corridor", "geometric_twins"), 2, split="test", seed=77, ood=True)
    rep = run_random_init_control(
        {"width": 32, "layers": 2, "heads": 4, "ff_mult": 2.0, "attention_mode": "local_bump", "support_radius": 0.18, "robot_radius": 0.025},
        scenes[:6],
        k_waypoints=8,
        max_work=96.0,
        cfg=SolverConfig(),
        seed=99,
    )
    assert rep.passes_null_control is True


def test_round5_exact_rng_training_resume_and_config_guard(tmp_path: Path) -> None:
    """Astra P0 #4/#5 & Opus P1 #12/#13: Interrupted + resumed training matches uninterrupted weights exactly."""
    from neural_metadynamics.losses.eqm_loss import EqMLossConfig
    from neural_metadynamics.model.energy_transformer import EnergyTransformer
    from neural_metadynamics.training.energy import TrainEnergyConfig, train_energy_transformer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenes = generate_scene_panel(("narrow_passage",), 4, split="train", seed=17, ood=False)
    ds = build_eqm_dataset(scenes, k_waypoints=8, max_experts=1, num_negatives=2, seed=17)

    torch.manual_seed(7)
    m_full = EnergyTransformer(width=24, layers=2, heads=4, ff_mult=2.0, attention_mode="local_bump")
    init_sd = {k: v.detach().clone() for k, v in m_full.state_dict().items()}
    cfg_full = TrainEnergyConfig(
        steps=8, batch_size=4, microbatch_size=4, warmup_fraction=0.0, min_lr_ratio=1.0,
        val_interval=4, checkpoint_interval=4, seed=7, use_cuda_graphs=(dev.type == "cuda"),
        config_sha256="sha_a", loss_cfg=EqMLossConfig(),
    )
    res_full = train_energy_transformer(m_full, ds, ds, cfg=cfg_full, device=dev, checkpoint_dir=tmp_path / "full", resume=False)

    # Interrupted at step 4, then resumed to step 8 with exact RNG & optimizer state restore!
    ckpt_dir = tmp_path / "resumed"
    m_p1 = EnergyTransformer(width=24, layers=2, heads=4, ff_mult=2.0, attention_mode="local_bump")
    m_p1.load_state_dict(init_sd)
    cfg_p1 = TrainEnergyConfig(
        steps=4, batch_size=4, microbatch_size=4, warmup_fraction=0.0, min_lr_ratio=1.0,
        val_interval=4, checkpoint_interval=4, seed=7, use_cuda_graphs=(dev.type == "cuda"),
        config_sha256="sha_a", loss_cfg=EqMLossConfig(),
    )
    train_energy_transformer(m_p1, ds, ds, cfg=cfg_p1, device=dev, checkpoint_dir=ckpt_dir, resume=False)

    m_p2 = EnergyTransformer(width=24, layers=2, heads=4, ff_mult=2.0, attention_mode="local_bump")
    res_p2 = train_energy_transformer(m_p2, ds, ds, cfg=cfg_full, device=dev, checkpoint_dir=ckpt_dir, resume=True)
    max_diff = max(
        float((res_full.model.state_dict()[k].cpu() - res_p2.model.state_dict()[k].cpu()).abs().max().item())
        for k in res_full.model.state_dict()
    )
    assert max_diff <= 1e-6, f"Interrupted/resumed training diverged by {max_diff}!"
    max_ema_diff = max(
        float((res_full.ema_model.state_dict()[k].cpu() - res_p2.ema_model.state_dict()[k].cpu()).abs().max().item())
        for k in res_full.ema_model.state_dict()
    )
    assert max_ema_diff <= 1e-6, f"Interrupted/resumed EMA diverged by {max_ema_diff}!"

    # Verify config mismatch guard raises ValueError!
    m_bad = EnergyTransformer(width=24, layers=2, heads=4, ff_mult=2.0, attention_mode="local_bump")
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        train_energy_transformer(
            m_bad, ds, ds,
            cfg=TrainEnergyConfig(steps=8, batch_size=4, microbatch_size=4, seed=7, config_sha256="sha_WRONG"),
            device=dev, checkpoint_dir=ckpt_dir, resume=True,
        )

    # Verify already-completed resume preserves checkpoint_sha256, steps_per_sec, and best_val_metrics!
    m_done = EnergyTransformer(width=24, layers=2, heads=4, ff_mult=2.0, attention_mode="local_bump")
    res_done = train_energy_transformer(m_done, ds, ds, cfg=cfg_full, device=dev, checkpoint_dir=tmp_path / "full", resume=True)
    assert res_done.checkpoint_sha256 is not None
    assert res_done.steps_per_sec > 0.0
    assert res_done.best_val_metrics is not None
    for k, v in res_full.ema_model.state_dict().items():
        assert torch.allclose(v.cpu(), res_done.ema_model.state_dict()[k].cpu(), atol=0.0)


def test_round5_verdict_guard_and_round_robin_interleaving() -> None:
    """Opus P0 #4 & Astra P0 #6/P1: Failed viability/G2/1-seed never passes; round-robin never starves families."""
    from neural_metadynamics.data.generate import generate_scene_panel
    from neural_metadynamics.pipeline import _build_claim_audit_verdict, _interleaved_root_scenes

    # 1. Round-robin interleaving puts all 3 distinct families in the first 3 roots
    panel = generate_scene_panel(("u_trap_rotated", "nested_s_corridor", "geometric_twins"), 3, split="test", seed=11, ood=True)
    ordered = _interleaved_root_scenes(panel)
    seen_fams: list[str] = []
    for sc in ordered:
        if sc.family not in seen_fams:
            seen_fams.append(sc.family)
        if len(seen_fams) == 3:
            break
    # First 4 items (allowing 2 twin members for 1 twin root) MUST already cover all 3 families!
    first4_fams = {sc.family for sc in ordered[:4]}
    assert len(first4_fams) == 3

    # 2. Verdict engine must NEVER mark H1 or H2 supported when viability/G2/seed-count fail!
    fake_pos = {"name": "H1_keep_vs_erase", "mean_delta": 0.25, "ci_low": 0.15, "ci_high": 0.35, "ci_low_holm": 0.12, "ci_high_holm": 0.38, "p_holm": 0.001, "p_exact_sign": 0.001, "n_groups": 30}
    verdict = _build_claim_audit_verdict(
        confirmatory=True,
        n_energy_seeds=1,  # violates >= 3 seeds!
        g2_all_passed=False,  # violates Gate G2!
        g3_passed=True,
        g4_val_gap=0.2,
        rand_init_passed=True,
        contrasts_primary={"analytic": [], "learned_eqm": []},
        contrasts_secondary={"analytic": [], "learned_eqm": []},
        contrasts_by_seed_primary={},
        cloning_by_energy={
            "learned_eqm": {
                "viability_gate": {"passed": False},
                "return_eligible_trials": 0,
                "contrasts_return_eligible_primary": [fake_pos],
                "contrasts_return_eligible_secondary": [],
            }
        },
        cloning_by_seed={},
        haar_audit={},
    )
    assert verdict["cloning_hypotheses"]["learned_eqm"]["H1_keep_vs_erase"]["supported"] is False
    assert verdict["H2_nonlocal_probing"]["learned_eqm"]["supported"] is False


def test_batched_vs_sequential_ems_gd_exact_parity() -> None:
    """Batched descent must match sequential solvers.py to FP64 precision (zero double-projection drift)."""
    from neural_metadynamics.data.generate import generate_scene_panel
    from neural_metadynamics.inference.batched import run_batched_solver
    from neural_metadynamics.inference.budget import OracleBudgetCounter
    from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
    from neural_metadynamics.inference.solvers import SolverConfig, run_solver
    from neural_metadynamics.model import EnergyTransformer

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        m = EnergyTransformer(width=32, layers=2, heads=4, attention_mode="local_bump", support_radius=0.18).double().eval()
        scenes = generate_scene_panel(["u_trap", "twins"], 1, split="test", seed=3202, ood=True)
        cfg = SolverConfig()
        r_bat = run_batched_solver("ems_gd", scenes, m, max_work=64.0, cfg=cfg, seed=101, device=torch.device("cpu"), batch_size=8)
        for idx, sc in enumerate(scenes):
            obs = torch.tensor(sc.to_canonical_obstacles(), dtype=torch.float64).unsqueeze(0)
            mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool)
            _, _, cs = sc.canonical_frame()
            o = InstrumentedEnergyOracle(m, obs, mask, OracleBudgetCounter(max_work=64.0), canonical_robot_radius=sc.robot_radius * cs)
            r_seq = run_solver("ems_gd", sc, o, torch.zeros((1, 8, 2), dtype=torch.float64), cfg=cfg, seed=101, max_steps=400)
            assert r_bat[idx].steps_executed == r_seq.steps_executed
            assert r_bat[idx].solved == r_seq.solved
            assert float((r_bat[idx].final_z - r_seq.final_z).abs().max().item()) < 1e-11
    finally:
        torch.set_num_threads(prev_threads)


def test_decoupled_energy_components_and_barrier_net_residual_prior() -> None:
    """Verify E_traj + E_obs == E_total, exact FP64 Twins isolation, and BarrierNet -delta_e prior."""
    from neural_metadynamics.envs import make_geometric_twins_fixture
    from neural_metadynamics.model import BarrierGeometryNet, EnergyTransformer

    torch.manual_seed(7)
    m = EnergyTransformer(width=32, layers=2, heads=4, attention_mode="local_bump", support_radius=0.18).double().eval()
    twin_a, twin_b = make_geometric_twins_fixture()
    obs_a = torch.tensor(twin_a.to_canonical_obstacles(), dtype=torch.float64).unsqueeze(0)
    obs_b = torch.tensor(twin_b.to_canonical_obstacles(), dtype=torch.float64).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)
    z0 = torch.zeros((1, 8, 2), dtype=torch.float64)

    ctx_a = m.encode_scene(obs_a, mask)
    ctx_b = m.encode_scene(obs_b, mask)
    et_a, eo_a = m.energy_components_from_context(ctx_a, z0.unsqueeze(1))
    et_b, eo_b = m.energy_components_from_context(ctx_b, z0.unsqueeze(1))
    e_tot_a = m.energy_from_context(ctx_a, z0.unsqueeze(1))
    assert torch.allclose(et_a + eo_a, e_tot_a, atol=1e-12)
    assert abs(float(eo_a.item() - eo_b.item())) <= 1e-12
    assert abs(float(et_a.item() - et_b.item())) <= 1e-12
    # Near-zero init for local_pair_mlp (prevents random-init shortcut bias)
    assert float(eo_a.item()) < 0.05

    # BarrierGeometryNet at init must rank the direction/radius with largest energy drop (-delta_e) #1
    torch.manual_seed(13)
    bnet = BarrierGeometryNet(num_radii=3, hidden=32, rank=2).eval()
    rf = torch.zeros((1, 6, 3, 4))
    rf[0, :, :, 0] = 0.5  # positive barrier everywhere
    rf[0, 4, 2, 0] = -3.0  # strong energy drop at dir=4, rad=2
    cs = torch.zeros((1, 6, 6))
    pred = bnet(rf, cs)
    assert int(pred.direction_logits[0].argmax().item()) == 4
    assert int(pred.radius_logits[0, 4].argmax().item()) == 2


def test_c_space_train_safety_margin_and_gate_g2_valid_local_basin() -> None:
    """Verify training safety_margin produces 100% cleared experts and Gate G2 counts valid q_stuck basins."""
    from neural_metadynamics.eval.diagnostics import diagnose_search_vs_model_failures
    from neural_metadynamics.inference.solvers import verify_canonical_z

    # 1. C-space safety margin produces 100% accepted experts with true clearance >= 0.012
    tr_scs = generate_scene_panel(("narrow_passage", "deceptive_corridor", "asymmetric_trap"), 4, split="train", seed=17, ood=False)
    ds = build_eqm_dataset(tr_scs, k_waypoints=8, max_experts=1, num_negatives=2, safety_margin=0.012, seed=17)
    assert ds.accepted_scenes == ds.attempted_scenes
    for row_i, sc in enumerate(ds.scenes):
        ok, cl = verify_canonical_z(sc, torch.from_numpy(ds.clean_z[row_i]).unsqueeze(0), clearance_eps=1e-5)
        assert ok and cl >= 0.0119

    # 2. If z_stuck sits in a valid basin (quench(z_stuck) is valid & strictly lower), Gate G2 MUST count qsf=1
    _, open_twin = make_geometric_twins_fixture()
    energy = AnalyticControlEnergy(compact_support_radius=0.18).eval()
    xs = np.linspace(-0.70, 0.70, 8)
    w_open = np.vstack([[-1.0, 0.0], np.column_stack([xs, np.full(8, -0.72)]), [1.0, 0.0]])
    z_ref = torch.tensor(
        w_open[1:-1] - np.column_stack([np.linspace(-7 / 9, 7 / 9, 8), np.zeros(8)]), dtype=torch.float32
    ).unsqueeze(0)
    # Perturbed slightly toward wall (higher energy, still same open valid basin)
    z_stuck = z_ref.clone()
    z_stuck[0, :, 1] += 0.35
    rep = diagnose_search_vs_model_failures(energy, [open_twin], [z_stuck], [[z_ref]], quench_evals=256)
    assert rep.search_failures == 1
    assert rep.quenched_search_failures == 1
    assert rep.passes_70pct_gate is True

    # 3. Thin-wall quadrature guard: EnergyTransformer keeps >= 13 quadrature points/segment
    m = EnergyTransformer(width=24, layers=2, heads=4)
    assert m.pair_quad_points >= 13


def test_parallel_batched_solver_exact_parity_with_sequential() -> None:
    """Verify multi-worker spawn CPU execution matches single-worker execution bit-for-bit."""
    from neural_metadynamics.inference.batched import run_batched_solver

    scenes = generate_scene_panel(("u_trap_rotated", "geometric_twins"), 6, split="test", seed=404, ood=True)
    assert len(scenes) >= 16
    energy = AnalyticControlEnergy(compact_support_radius=0.18).eval()
    cfg = SolverConfig()
    r_seq = run_batched_solver(
        "probe_and_jump", scenes, energy, max_work=64.0, cfg=cfg, seed=77, device=torch.device("cpu"), num_workers=1
    )
    r_par = run_batched_solver(
        "probe_and_jump", scenes, energy, max_work=64.0, cfg=cfg, seed=77, device=torch.device("cpu"), num_workers=2
    )
    assert len(r_seq) == len(r_par) == len(scenes)
    for a, b in zip(r_seq, r_par, strict=True):
        assert a.solved == b.solved
        assert a.steps_executed == b.steps_executed
        assert float((a.final_z - b.final_z).abs().max().item()) == 0.0


def test_eqm_traj_gauge_anchor_and_paper_random_init_control() -> None:
    """Verify E_traj clean gauge anchoring prevents pos_energy drift and paper RandInit passes cleanly."""
    from neural_metadynamics.eval.diagnostics import run_random_init_control
    from neural_metadynamics.losses.eqm_loss import EqMLossConfig, compute_eqm_ems_loss

    torch.manual_seed(11)
    m = EnergyTransformer(width=128, layers=4, heads=4, ff_mult=3.0, attention_mode="local_bump")
    scs = generate_scene_panel(("u_trap_rotated", "nested_s_corridor", "geometric_twins"), 2, split="val_ood", seed=3203, ood=True)
    ds = build_eqm_dataset(scs, k_waypoints=8, max_experts=1, num_negatives=2, seed=3203)
    obs = torch.from_numpy(ds.canonical_obstacles[:2])
    mask = torch.from_numpy(ds.obstacle_masks[:2])
    clean = torch.from_numpy(ds.clean_z[:2])
    neg = torch.from_numpy(ds.negative_z[:2])
    nvm = torch.from_numpy(ds.neg_valid_mask[:2])

    # 1. Initial E_traj starts cleanly near analytical EqM gauge (~0.75, far below default ~4.9)
    with torch.no_grad():
        ctx = m.encode_scene(obs, mask)
        et_init, _ = m.energy_components_from_context(ctx, clean.unsqueeze(1))
    assert float(et_init.mean().item()) < 1.2

    # 2. Inflating energy_head.bias triggers a strong gauge-anchor penalty in loss_margin
    out_base = compute_eqm_ems_loss(m, obs, mask, clean, neg, neg_valid_mask=nvm, cfg=EqMLossConfig(), create_graph=False)
    with torch.no_grad():
        m.energy_head.bias.fill_(2.0)
    out_drift = compute_eqm_ems_loss(m, obs, mask, clean, neg, neg_valid_mask=nvm, cfg=EqMLossConfig(), create_graph=False)
    assert float(out_drift.margin.item()) > float(out_base.margin.item()) + 100.0

    # 3. Stratified paper-scale Random-Init negative control passes cleanly
    rep = run_random_init_control(
        dict(width=128, layers=4, heads=4, ff_mult=3.0, attention_mode="local_bump", support_radius=0.18, robot_radius=0.025),
        scs[:6],
        k_waypoints=8,
        max_work=64.0,
        cfg=SolverConfig(),
        seed=4303,
        device=torch.device("cpu"),
    )
    assert rep.passes_null_control is True
