"""Exact dense Hessian diagnostics (FP32/FP64) and Randomized Lanczos HVP eigenmode extraction."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle


@dataclass(frozen=True, slots=True)
class SpectrumEstimate:
    """Extracted algebraic extreme eigenmodes from Lanczos or exact Hessian."""

    eigenvalues: Tensor  # [M] sorted ascending (smallest first, largest last)
    eigenvectors: Tensor  # [M, D] unit-norm rows
    ritz_residuals: Tensor  # [M] residual norm bounds
    steps_taken: int


def exact_dense_hessian(
    oracle: InstrumentedEnergyOracle, z: Tensor, *, strict: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact [D, D] Hessian for a single trajectory z [1, K, d] via D cached HVPs.

    Preserves oracle.dtype (exact FP64 when auditing a double-precision model).
    """
    if z.shape[0] != 1:
        raise ValueError("exact_dense_hessian expects single-item batch [1, K, d]")
    d_dim = int(z[0].numel())
    dtype = oracle.dtype
    e, g, hvp_fn = oracle.hvp_context(z, strict=strict)
    cols: list[Tensor] = []
    eye = torch.eye(d_dim, device=z.device, dtype=dtype)
    for i in range(d_dim):
        hv = hvp_fn(eye[i].view_as(z), retain=(i + 1 < d_dim))
        cols.append(hv.reshape(-1))
    hess = torch.stack(cols, dim=1)
    hess = 0.5 * (hess + hess.T)
    return e, g, hess


def exact_dense_hessian_with_asymmetry(
    oracle: InstrumentedEnergyOracle, z: Tensor, *, strict: bool = True
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Return (E, grad, symmetrized_H, pre_symmetrization_asymmetry_fro) for audit logging."""
    if z.shape[0] != 1:
        raise ValueError("exact_dense_hessian_with_asymmetry expects [1, K, d]")
    d_dim = int(z[0].numel())
    dtype = oracle.dtype
    e, g, hvp_fn = oracle.hvp_context(z, strict=strict)
    cols: list[Tensor] = []
    eye = torch.eye(d_dim, device=z.device, dtype=dtype)
    for i in range(d_dim):
        hv = hvp_fn(eye[i].view_as(z), retain=(i + 1 < d_dim))
        cols.append(hv.reshape(-1))
    raw_h = torch.stack(cols, dim=1)
    asym = float((raw_h - raw_h.T).norm().item())
    hess = 0.5 * (raw_h + raw_h.T)
    return e, g, hess, asym


def randomized_lanczos(
    oracle: InstrumentedEnergyOracle,
    z: Tensor,
    *,
    steps: int = 8,
    largest_modes: int = 2,
    smallest_modes: int = 2,
    generator: torch.Generator | None = None,
    strict: bool = True,
) -> tuple[Tensor, Tensor, SpectrumEstimate]:
    """Single-Krylov Randomized Lanczos with 2-pass MGS reorthogonalization & scale-aware breakdown.

    Recovers BOTH smallest (soft) and largest (stiff) algebraic Ritz eigenmodes in `steps` HVPs.
    """
    if z.shape[0] != 1:
        raise ValueError("randomized_lanczos expects batch size 1 ([1, K, d])")
    d_dim = int(z[0].numel())
    dtype = oracle.dtype
    m_max = min(steps, d_dim)
    e, g, hvp_fn = oracle.hvp_context(z, strict=strict)

    q_init = torch.randn((d_dim,), device=z.device, dtype=dtype, generator=generator)
    q_init = q_init / q_init.norm().clamp(min=1e-12)

    q_basis: list[Tensor] = [q_init]
    alphas: list[Tensor] = []
    betas: list[Tensor] = []
    final_beta = 0.0
    h_scale = 1.0
    restarted = False

    for j in range(m_max):
        if strict and not oracle.budget.can_afford(hvp=1):
            break
        v = hvp_fn(q_basis[j].view_as(z), retain=(j + 1 < m_max)).reshape(-1)
        h_scale = max(h_scale, float(v.norm().item()))
        if j > 0:
            v = v - betas[-1] * q_basis[j - 1]
        alpha_j = torch.dot(q_basis[j], v)
        alphas.append(alpha_j)
        v = v - alpha_j * q_basis[j]

        for _ in range(2):
            for prev_q in q_basis:
                v = v - torch.dot(prev_q, v) * prev_q

        beta_j = v.norm()
        final_beta = float(beta_j.item())
        break_tol = max(1e-7, 1e-6 * h_scale)
        if j + 1 < m_max:
            if final_beta < break_tol:
                cand = torch.randn((d_dim,), device=z.device, dtype=dtype, generator=generator)
                for _ in range(2):
                    for prev_q in q_basis:
                        cand = cand - torch.dot(prev_q, cand) * prev_q
                cnorm = float(cand.norm().item())
                if cnorm < 1e-7:
                    break
                betas.append(torch.zeros((), device=z.device, dtype=dtype))
                q_basis.append(cand / cnorm)
                restarted = True
            else:
                betas.append(beta_j)
                q_basis.append(v / beta_j)

    m_actual = len(alphas)
    if m_actual == 0:
        empty_v = torch.zeros((0, d_dim), device=z.device, dtype=dtype)
        empty_e = torch.zeros((0,), device=z.device, dtype=dtype)
        return e, g, SpectrumEstimate(empty_e, empty_v, empty_e, 0)

    t_mat = torch.zeros((m_actual, m_actual), device=z.device, dtype=torch.float64)
    for j in range(m_actual):
        t_mat[j, j] = alphas[j].double()
        if j + 1 < m_actual:
            t_mat[j, j + 1] = betas[j].double()
            t_mat[j + 1, j] = betas[j].double()

    evals, evecs_t = torch.linalg.eigh(t_mat)
    q_mat = torch.stack(q_basis[:m_actual], dim=0).double()
    ritz_vecs = (evecs_t.T @ q_mat).to(dtype=dtype)
    ritz_vecs = ritz_vecs / ritz_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    ritz_res = (abs(final_beta) * evecs_t[-1, :].abs()).to(dtype=dtype)
    if restarted:
        # Conservative floor when breakdown restart split Krylov blocks
        ritz_res = ritz_res.clamp(min=1e-5 * h_scale)

    chosen: list[int] = []
    for idx in range(min(smallest_modes, m_actual)):
        chosen.append(idx)
    for idx in range(max(0, m_actual - largest_modes), m_actual):
        if idx not in chosen:
            chosen.append(idx)
    sel = torch.tensor(chosen, device=z.device, dtype=torch.long)

    return (
        e,
        g,
        SpectrumEstimate(
            eigenvalues=evals.to(dtype=dtype)[sel],
            eigenvectors=ritz_vecs[sel],
            ritz_residuals=ritz_res[sel],
            steps_taken=m_actual,
        ),
    )
