"""Nonlocal multi-radius directional probing shared identically by Neural Metadynamics and Probe-and-Jump."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from neural_metadynamics.inference.curvature import randomized_lanczos
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle

ProjectFn = Callable[[Tensor], Tensor]


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Complete nonlocal probe tensor bundle (shared fairly with Probe-and-Jump)."""

    has_probes: bool
    base_energy: float
    base_grad: Tensor  # [1, K, d]
    signed_directions: Tensor  # [M_dir, D] unit vectors (+v and -v)
    radii: Tensor  # [R] nominal probe radii
    probe_points: Tensor  # [M_dir, R, K, d] post-projection candidate states
    probe_energies: Tensor  # [M_dir, R] evaluated E(z_csr)
    radial_features: Tensor  # [1, M_dir, R, 4] (delta_E, radius, slope, proj_distort)
    candidate_scalars: Tensor  # [1, M_dir, 6] (curv, grad_align, max_barrier, term_drop, min_E_diff, best_r)
    candidate_mask: Tensor  # [1, M_dir] bool (True = genuine non-degenerate evaluated direction)
    eigenvalues: Tensor  # [M_eig]


def project_residual(z: Tensor, bound: float = 1.25) -> Tensor:
    """Fallback box projection on residual coordinates."""
    return z.clamp(min=-bound, max=bound)


def project_norm_ball(z: Tensor, radius: float) -> Tensor:
    """O(D)-equivariant Euclidean ball projection (required for Haar orthogonal invariance)."""
    orig = z.shape
    flat = z.reshape(orig[0], -1)
    nrm = flat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = torch.clamp(radius / nrm, max=1.0)
    return (flat * scale).view(orig)


def run_nonlocal_probes(
    oracle: InstrumentedEnergyOracle,
    z: Tensor,
    *,
    lanczos_steps: int = 6,
    largest_modes: int = 2,
    smallest_modes: int = 2,
    random_directions: int = 2,
    base_radii: tuple[float, ...] = (0.04, 0.10, 0.22, 0.44),
    residual_bound: float = 1.25,
    scale_radii_by_sqrt_k: bool = True,
    project_fn: ProjectFn | None = None,
    generator: torch.Generator | None = None,
) -> ProbeResult:
    """Extract curvature directions + random orthogonal directions and probe both signs at R radii.

    Strictly charges every HVP and every probe energy evaluation to `oracle.budget`.
    Never fabricates dummy energies when remaining budget cannot afford a signed pair.
    """
    if z.shape[0] != 1:
        raise ValueError("run_nonlocal_probes expects batch size 1 ([1, K, d])")
    _, k_pts, d_coord = z.shape
    d_dim = k_pts * d_coord
    device = z.device
    dtype = oracle.dtype
    proj = project_fn if project_fn is not None else (lambda t: project_residual(t, bound=residual_bound))

    e0_t, g0, spec = randomized_lanczos(
        oracle,
        z,
        steps=lanczos_steps,
        largest_modes=largest_modes,
        smallest_modes=smallest_modes,
        generator=generator,
        strict=True,
    )
    e0 = float(e0_t[0].item())

    dirs: list[Tensor] = [spec.eigenvectors[i] for i in range(spec.eigenvectors.shape[0])]
    curvs: list[float] = [float(spec.eigenvalues[i].item()) for i in range(spec.eigenvalues.shape[0])]

    for _ in range(random_directions):
        rv = torch.randn((d_dim,), device=device, dtype=dtype, generator=generator)
        for prev in dirs:
            rv = rv - torch.dot(prev, rv) * prev
        rn = float(rv.norm().item())
        if rn > 1e-6:
            dirs.append(rv / rn)
            curvs.append(0.0)

    if not dirs:
        rv = torch.randn((d_dim,), device=device, dtype=dtype, generator=generator)
        dirs.append(rv / rv.norm().clamp(min=1e-12))
        curvs.append(0.0)

    signed_list: list[Tensor] = []
    signed_curv: list[float] = []
    for v, c in zip(dirs, curvs, strict=True):
        signed_list.append(v)
        signed_curv.append(c)
        signed_list.append(-v)
        signed_curv.append(c)

    signed_dirs = torch.stack(signed_list, dim=0)  # [M_dir, D]
    m_dir = signed_dirs.shape[0]
    scale_k = math.sqrt(float(k_pts)) if scale_radii_by_sqrt_k else 1.0
    radii = torch.tensor([r * scale_k for r in base_radii], device=device, dtype=dtype)
    r_cnt = radii.shape[0]

    z_flat = z.to(dtype=dtype).reshape(1, 1, d_dim)
    raw_probes = z_flat + signed_dirs.unsqueeze(1) * radii.view(1, r_cnt, 1)  # [M_dir, R, D]
    proj_probes = proj(raw_probes.reshape(m_dir * r_cnt, k_pts, d_coord)).view(m_dir, r_cnt, k_pts, d_coord)

    # Strict admission control (handles infinite work budget + wall-clock expiry safely!)
    max_rows = oracle.budget.max_affordable_energy_rows()
    max_pairs = min(m_dir // 2, max_rows // (2 * r_cnt))
    if max_pairs < 1:
        empty_e = torch.zeros((0, r_cnt), device=device, dtype=dtype)
        rf = torch.zeros((1, 0, r_cnt, 4), device=device, dtype=dtype)
        cs = torch.zeros((1, 0, 6), device=device, dtype=dtype)
        cm = torch.zeros((1, 0), device=device, dtype=torch.bool)
        return ProbeResult(
            has_probes=False,
            base_energy=e0,
            base_grad=g0,
            signed_directions=signed_dirs[:0],
            radii=radii,
            probe_points=proj_probes[:0],
            probe_energies=empty_e,
            radial_features=rf,
            candidate_scalars=cs,
            candidate_mask=cm,
            eigenvalues=spec.eigenvalues,
        )

    m_dir = max_pairs * 2
    signed_dirs = signed_dirs[:m_dir]
    signed_curv = signed_curv[:m_dir]
    raw_probes = raw_probes[:m_dir]
    proj_probes = proj_probes[:m_dir]
    total_probes = m_dir * r_cnt

    eval_flat = proj_probes.reshape(total_probes, k_pts, d_coord)
    energies = oracle.energy(eval_flat, strict=True).view(m_dir, r_cnt)
    oracle.budget.charge(projection=total_probes, strict=False)

    delta_e = energies - e0
    actual_disp = (proj_probes.reshape(m_dir, r_cnt, d_dim) - z_flat).norm(dim=-1)
    # Mark completely degenerate projected directions as masked out
    cand_valid = (actual_disp.max(dim=-1).values > 1e-4).unsqueeze(0)  # [1, M_dir]
    slope = delta_e / actual_disp.clamp(min=1e-6)
    proj_distort = (proj_probes.reshape(m_dir, r_cnt, d_dim) - raw_probes).norm(dim=-1) / radii.view(1, r_cnt).clamp(min=1e-6)
    rad_exp = radii.view(1, r_cnt).expand(m_dir, r_cnt)
    radial_features = torch.stack([delta_e, rad_exp, slope, proj_distort], dim=-1).unsqueeze(0)

    g_flat = g0.reshape(-1)
    g_norm = g_flat.norm().clamp(min=1e-8)
    grad_align = (signed_dirs @ g_flat) / g_norm
    curv_t = torch.tensor(signed_curv, device=device, dtype=dtype)
    max_barrier = delta_e.max(dim=-1).values
    term_drop = delta_e[:, -1]
    min_drop, best_r_idx = delta_e.min(dim=-1)
    best_r_val = radii[best_r_idx]
    candidate_scalars = torch.stack(
        [curv_t, grad_align, max_barrier, term_drop, min_drop, best_r_val], dim=-1
    ).unsqueeze(0)

    return ProbeResult(
        has_probes=True,
        base_energy=e0,
        base_grad=g0,
        signed_directions=signed_dirs,
        radii=radii,
        probe_points=proj_probes,
        probe_energies=energies,
        radial_features=radial_features,
        candidate_scalars=candidate_scalars,
        candidate_mask=cand_valid,
        eigenvalues=spec.eigenvalues,
    )
