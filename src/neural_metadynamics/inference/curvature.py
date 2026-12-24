"""Exact dense Hessian diagnostics and Randomized Lanczos HVP extreme-eigenmode extraction."""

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
    """Compute exact [D, D] Hessian for a single trajectory z [1, K, d] via D cached HVPs."""
    if z.shape[0] != 1:
        raise ValueError("exact_dense_hessian expects single-item batch [1, K, d]")
    d_dim = int(z[0].numel())
    e, g, hvp_fn = oracle.hvp_context(z, strict=strict)
    cols: list[Tensor] = []
    eye = torch.eye(d_dim, device=z.device, dtype=torch.float32)
    for i in range(d_dim):
        hv = hvp_fn(eye[i].view_as(z), retain=(i + 1 < d_dim))
        cols.append(hv.reshape(-1))
    hess = torch.stack(cols, dim=1)
    hess = 0.5 * (hess + hess.T)
    return e, g, hess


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
    """Single-Krylov Randomized Lanczos with 2-pass MGS reorthogonalization.

    Recovers BOTH smallest (soft) and largest (stiff) algebraic Ritz eigenmodes in `steps` HVPs.
    """
    if z.shape[0] != 1:
        raise ValueError("randomized_lanczos expects batch size 1 ([1, K, d])")
    d_dim = int(z[0].numel())
    m_max = min(steps, d_dim)
    e, g, hvp_fn = oracle.hvp_context(z, strict=strict)

    q_init = torch.randn((d_dim,), device=z.device, dtype=torch.float32, generator=generator)
    q_init = q_init / q_init.norm().clamp(min=1e-12)

    q_basis: list[Tensor] = [q_init]
    alphas: list[Tensor] = []
    betas: list[Tensor] = []
    final_beta = 0.0

    for j in range(m_max):
        if strict and not oracle.budget.can_afford(hvp=1):
            break
        v = hvp_fn(q_basis[j].view_as(z), retain=(j + 1 < m_max)).reshape(-1)
        if j > 0:
            v = v - betas[-1] * q_basis[j - 1]
        alpha_j = torch.dot(q_basis[j], v)
        alphas.append(alpha_j)
        v = v - alpha_j * q_basis[j]

        # Two-pass modified Gram-Schmidt reorthogonalization for numerical stability
        for _ in range(2):
            for prev_q in q_basis:
                v = v - torch.dot(prev_q, v) * prev_q

        beta_j = v.norm()
        final_beta = float(beta_j.item())
        if j + 1 < m_max:
            if final_beta < 1e-7:
                # Deterministic orthogonal restart on Krylov breakdown
                cand = torch.randn((d_dim,), device=z.device, dtype=torch.float32, generator=generator)
                for _ in range(2):
                    for prev_q in q_basis:
                        cand = cand - torch.dot(prev_q, cand) * prev_q
                cnorm = float(cand.norm().item())
                if cnorm < 1e-7:
                    break
                betas.append(torch.zeros((), device=z.device, dtype=torch.float32))
                q_basis.append(cand / cnorm)
            else:
                betas.append(beta_j)
                q_basis.append(v / beta_j)

    m_actual = len(alphas)
    if m_actual == 0:
        empty_v = torch.zeros((0, d_dim), device=z.device, dtype=torch.float32)
        empty_e = torch.zeros((0,), device=z.device, dtype=torch.float32)
        return e, g, SpectrumEstimate(empty_e, empty_v, empty_e, 0)

    # Assemble tridiagonal matrix T in FP64 for exact eigendecomposition
    t_mat = torch.zeros((m_actual, m_actual), device=z.device, dtype=torch.float64)
    for j in range(m_actual):
        t_mat[j, j] = alphas[j].double()
        if j + 1 < m_actual:
            t_mat[j, j + 1] = betas[j].double()
            t_mat[j + 1, j] = betas[j].double()

    evals, evecs_t = torch.linalg.eigh(t_mat)  # ascending order
    q_mat = torch.stack(q_basis[:m_actual], dim=0).double()  # [m, D]
    ritz_vecs = (evecs_t.T @ q_mat).float()  # [m, D]
    ritz_vecs = ritz_vecs / ritz_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    ritz_res = (abs(final_beta) * evecs_t[-1, :].abs()).float()

    # Pick unique indices: smallest_modes from front, largest_modes from back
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
            eigenvalues=evals.float()[sel],
            eigenvectors=ritz_vecs[sel],
            ritz_residuals=ritz_res[sel],
            steps_taken=m_actual,
        ),
    )
