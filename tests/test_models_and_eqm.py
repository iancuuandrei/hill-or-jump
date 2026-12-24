"""Tests for EnergyTransformer invariance, local-bump Geometric Twins isolation, EqM, and HVP."""

from __future__ import annotations

import math

import torch

from neural_metadynamics.envs import make_geometric_twins_fixture
from neural_metadynamics.inference import (
    AnisotropicMemoryBank,
    InstrumentedEnergyOracle,
    OracleBudgetCounter,
    exact_dense_hessian,
    randomized_lanczos,
)
from neural_metadynamics.losses import EqMLossConfig, compute_eqm_ems_loss
from neural_metadynamics.model import (
    AnalyticControlEnergy,
    BarrierGeometryNet,
    EnergyTransformer,
)


def test_se2_invariance_and_obstacle_permutation_invariance() -> None:
    torch.manual_seed(0)
    model = EnergyTransformer(width=32, layers=2, heads=4, attention_mode="global").eval()
    twin_a, _ = make_geometric_twins_fixture(angle_rad=0.0)
    twin_rot, _ = make_geometric_twins_fixture(angle_rad=1.234)

    obs_0 = torch.tensor(twin_a.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    obs_r = torch.tensor(twin_rot.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    # Also test swapping capsule endpoints (a <-> b) and permuting obstacle order
    obs_perm = obs_0[:, [1, 0], :].clone()
    obs_perm[:, :, :2], obs_perm[:, :, 2:4] = obs_perm[:, :, 2:4].clone(), obs_perm[:, :, :2].clone()
    mask = torch.ones((1, 2), dtype=torch.bool)
    z = torch.randn((1, 8, 2), dtype=torch.float32) * 0.2

    e0 = model(obs_0, mask, z)
    er = model(obs_r, mask, z)
    ep = model(obs_perm, mask, z)
    assert torch.allclose(e0, er, atol=1e-5)
    assert torch.allclose(e0, ep, atol=1e-5)


def test_local_bump_geometric_twins_strict_indistinguishability() -> None:
    """Compact-support local_bump attention guarantees ZERO far-closure leakage at z=0."""
    torch.manual_seed(7)
    # At straight line y=0, distance from closure surface (y=±0.30, r=0.055) is 0.245 > support_radius=0.18
    model = EnergyTransformer(
        width=32, layers=2, heads=4, attention_mode="local_bump", support_radius=0.18
    ).eval()
    twin_a, twin_b = make_geometric_twins_fixture()
    obs_a = torch.tensor(twin_a.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    obs_b = torch.tensor(twin_b.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)
    z0 = torch.zeros((1, 8, 2), dtype=torch.float32)

    oa = InstrumentedEnergyOracle(model, obs_a, mask, OracleBudgetCounter())
    ob = InstrumentedEnergyOracle(model, obs_b, mask, OracleBudgetCounter())
    ea, ga, ha = exact_dense_hessian(oa, z0)
    eb, gb, hb = exact_dense_hessian(ob, z0)

    assert abs(float(ea[0] - eb[0])) <= 1e-6
    assert float((ga - gb).norm() / (1.0 + ga.norm())) <= 1e-5
    assert float((ha - hb).norm() / (1.0 + ha.norm())) <= 1e-4

    # Same strict check for compact-support AnalyticControlEnergy
    analytic = AnalyticControlEnergy(compact_support_radius=0.18).eval()
    oa2 = InstrumentedEnergyOracle(analytic, obs_a, mask, OracleBudgetCounter())
    ob2 = InstrumentedEnergyOracle(analytic, obs_b, mask, OracleBudgetCounter())
    ea2, ga2, ha2 = exact_dense_hessian(oa2, z0)
    eb2, gb2, hb2 = exact_dense_hessian(ob2, z0)
    assert abs(float(ea2[0] - eb2[0])) <= 1e-6
    assert float((ga2 - gb2).norm()) <= 1e-6
    assert float((ha2 - hb2).norm()) <= 1e-5


def test_eqm_loss_mixed_gradients_and_clean_zero_target() -> None:
    torch.manual_seed(11)
    model = EnergyTransformer(width=24, layers=2, heads=4)
    obs = torch.randn((4, 3, 5)) * 0.3
    obs[..., 4] = 0.1
    mask = torch.ones((4, 3), dtype=torch.bool)
    clean = torch.randn((4, 8, 2)) * 0.2
    neg = torch.randn((4, 2, 8, 2)) * 0.2

    out = compute_eqm_ems_loss(model, obs, mask, clean, neg, cfg=EqMLossConfig())
    out.total.backward()
    grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(math.isfinite(g) for g in grad_norms)
    assert sum(grad_norms) > 0.0


def test_lanczos_matches_dense_hessian_extremes() -> None:
    torch.manual_seed(19)
    model = EnergyTransformer(width=24, layers=2, heads=4).eval()
    twin_a, _ = make_geometric_twins_fixture()
    obs = torch.tensor(twin_a.to_canonical_obstacles(), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)
    z = torch.randn((1, 8, 2), dtype=torch.float32) * 0.15

    oracle_dense = InstrumentedEnergyOracle(model, obs, mask, OracleBudgetCounter())
    _, _, hess = exact_dense_hessian(oracle_dense, z)
    true_evals = torch.linalg.eigvalsh(hess)

    oracle_lanc = InstrumentedEnergyOracle(model, obs, mask, OracleBudgetCounter())
    gen = torch.Generator().manual_seed(42)
    _, _, spec = randomized_lanczos(
        oracle_lanc, z, steps=16, largest_modes=2, smallest_modes=2, generator=gen
    )
    assert float(spec.eigenvalues[0] - true_evals[0]).__abs__() < 1e-3
    assert float(spec.eigenvalues[-1] - true_evals[-1]).__abs__() < 1e-3


def test_anisotropic_memory_gradient_and_sham_invariance() -> None:
    torch.manual_seed(23)
    bank = AnisotropicMemoryBank(capacity=4, geometry="localized_low_rank", perp_width=0.6)
    mu = torch.randn((16,))
    l_fac = torch.randn((16, 2))
    bank.deposit(mu, l_fac, amplitude=1.8, lifetime=32.0, step=0, use_well_tempered=False)

    z = (mu + 0.15 * torch.randn((16,))).view(1, 8, 2)
    v, g = bank.energy_and_grad(z, step=5)

    # Finite-difference check on analytic gradient
    eps = 1e-4
    g_fd = torch.zeros_like(g)
    for idx in range(16):
        dz = torch.zeros((16,))
        dz[idx] = eps
        vp, _ = bank.energy_and_grad((z.reshape(-1) + dz).view(1, 8, 2), step=5)
        vm, _ = bank.energy_and_grad((z.reshape(-1) - dz).view(1, 8, 2), step=5)
        g_fd.reshape(-1)[idx] = (vp[0] - vm[0]) / (2.0 * eps)
    assert torch.allclose(g, g_fd, atol=2e-3, rtol=2e-3)

    # Exact Sham invariance at crossing state z_c: V_sham(z_c) == V(z_c) and ||grad|| preserved!
    sham = bank.make_sham_rotated(z, generator=torch.Generator().manual_seed(99))
    vs, gs = sham.energy_and_grad(z, step=5)
    assert torch.allclose(v, vs, atol=1e-5)
    assert torch.allclose(g.norm(), gs.norm(), atol=1e-5)


def test_barrier_net_permutation_equivariance() -> None:
    torch.manual_seed(31)
    net = BarrierGeometryNet(num_radii=4, candidate_scalar_dim=6, hidden=32, rank=2).eval()
    rf = torch.randn((2, 6, 4, 4))
    cs = torch.randn((2, 6, 6))
    perm = torch.tensor([3, 0, 5, 1, 4, 2])

    p1 = net(rf, cs)
    p2 = net(rf[:, perm], cs[:, perm])
    assert torch.allclose(p1.direction_logits[:, perm], p2.direction_logits, atol=1e-5)
    assert torch.allclose(p1.radius_logits[:, perm], p2.radius_logits, atol=1e-5)
    assert torch.allclose(p1.basis_weights[:, perm], p2.basis_weights, atol=1e-5)
    assert torch.allclose(p1.write_logit, p2.write_logit, atol=1e-5)
    assert torch.allclose(p1.amplitude, p2.amplitude, atol=1e-5)
    assert torch.allclose(p1.lifetime, p2.lifetime, atol=1e-5)
