"""Anisotropic low-rank / localized plastic memory bank, Sham rotation, and Explicit Tabu."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

MemoryGeometry = Literal["low_rank_ridge", "localized_low_rank"]


@dataclass(slots=True)
class MemoryRecord:
    """Single anisotropic Gaussian bias record deposited at stagnation."""

    center: Tensor  # [D]
    factor: Tensor  # [D, r] precision factor L_j (A_j = L_j L_j^T + sigma_perp^-2 I)
    amplitude0: float
    lifetime: float
    birth_step: int
    iso_inv_var: float = 0.0  # sigma_perp^-2 (>0 for localized_low_rank, 0 for pure low_rank_ridge)

    def current_amplitude(self, step: int) -> float:
        age = max(0, step - self.birth_step)
        return self.amplitude0 * math.exp(-float(age) / max(self.lifetime, 1e-6))

    def clone(self) -> MemoryRecord:
        return MemoryRecord(
            center=self.center.detach().clone(),
            factor=self.factor.detach().clone(),
            amplitude0=self.amplitude0,
            lifetime=self.lifetime,
            birth_step=self.birth_step,
            iso_inv_var=self.iso_inv_var,
        )


@dataclass(slots=True)
class AnisotropicMemoryBank:
    """Plastic memory V_t(z) = sum_j a_j(t) exp(-0.5 (z - mu_j)^T A_j (z - mu_j))."""

    capacity: int = 8
    geometry: MemoryGeometry = "localized_low_rank"
    perp_width: float = 0.75
    max_amplitude: float = 4.0
    max_force: float = 8.0
    well_tempered_bias: float = 2.0
    records: list[MemoryRecord] = field(default_factory=list)

    def clone(self) -> AnisotropicMemoryBank:
        return AnisotropicMemoryBank(
            capacity=self.capacity,
            geometry=self.geometry,
            perp_width=self.perp_width,
            max_amplitude=self.max_amplitude,
            max_force=self.max_force,
            well_tempered_bias=self.well_tempered_bias,
            records=[r.clone() for r in self.records],
        )

    def clear(self) -> None:
        self.records.clear()

    def deposit(
        self,
        center: Tensor,
        factor: Tensor,
        amplitude: float,
        lifetime: float,
        step: int,
        *,
        use_well_tempered: bool = True,
    ) -> MemoryRecord:
        """Deposit a bounded, well-tempered anisotropic bias record with deterministic eviction."""
        c_flat = center.detach().float().reshape(-1).clone()
        l_mat = factor.detach().float().clone()
        if l_mat.ndim == 1:
            l_mat = l_mat.unsqueeze(-1)
        iso_inv = (1.0 / (self.perp_width * self.perp_width)) if self.geometry == "localized_low_rank" else 0.0

        # Well-tempered scaling: a_new = min(a_max, a_pred * exp(-V_t(mu) / T_bias))
        a_eff = float(amplitude)
        if use_well_tempered and self.records and self.well_tempered_bias > 0.0:
            v_here, _ = self.energy_and_grad(c_flat.unsqueeze(0), step)
            a_eff *= math.exp(-float(v_here[0].item()) / self.well_tempered_bias)
        a_eff = min(a_eff, self.max_amplitude)

        # Enforce exact analytical max-force cap: sup ||grad V_j|| <= a_j * sqrt(||A_j||_2) / sqrt(e)
        if self.max_force > 0.0:
            # Largest singular value of L_j gives sqrt(||L_j L_j^T||_2)
            s_max = float(torch.linalg.svdvals(l_mat).max().item()) if l_mat.numel() > 0 else 0.0
            a_norm_sqrt = math.sqrt(s_max * s_max + iso_inv)
            if a_norm_sqrt > 1e-8:
                a_cap = self.max_force * math.sqrt(math.e) / a_norm_sqrt
                a_eff = min(a_eff, a_cap)

        rec = MemoryRecord(
            center=c_flat,
            factor=l_mat,
            amplitude0=max(0.0, a_eff),
            lifetime=max(1.0, float(lifetime)),
            birth_step=step,
            iso_inv_var=iso_inv,
        )
        if len(self.records) >= self.capacity:
            # Deterministic eviction of smallest decayed amplitude (tie-break: oldest birth_step)
            evict_idx = min(
                range(len(self.records)),
                key=lambda i: (self.records[i].current_amplitude(step), self.records[i].birth_step, i),
            )
            self.records[evict_idx] = rec
        else:
            self.records.append(rec)
        return rec

    def energy_and_grad(self, z: Tensor, step: int) -> tuple[Tensor, Tensor]:
        """Exact analytic V_t(z) [B] and grad_z V_t(z) matching z shape."""
        orig_shape = z.shape
        z_flat = z.detach().float().reshape(orig_shape[0], -1)  # [B, D]
        bsz = z_flat.shape[0]
        v_tot = torch.zeros((bsz,), device=z.device, dtype=torch.float32)
        g_tot = torch.zeros_like(z_flat)

        for rec in self.records:
            a_t = rec.current_amplitude(step)
            if a_t <= 1e-9:
                continue
            mu = rec.center.to(z.device)
            l_mat = rec.factor.to(z.device)  # [D, r]
            delta = z_flat - mu.unsqueeze(0)  # [B, D]
            u = delta @ l_mat  # [B, r]
            quad = (u * u).sum(dim=-1)  # [B]
            a_delta = u @ l_mat.T  # [B, D] = delta @ (L L^T)
            if rec.iso_inv_var > 0.0:
                quad = quad + rec.iso_inv_var * (delta * delta).sum(dim=-1)
                a_delta = a_delta + rec.iso_inv_var * delta
            v_j = a_t * torch.exp(-0.5 * quad.clamp(max=80.0))  # [B]
            v_tot = v_tot + v_j
            g_tot = g_tot - v_j.unsqueeze(-1) * a_delta

        return v_tot, g_tot.view(orig_shape)

    def make_sham_rotated(
        self, crossing_state: Tensor, *, generator: torch.Generator | None = None
    ) -> AnisotropicMemoryBank:
        """Exact Sham control: rotate stored geometry around z_c by an orthogonal matrix Q.

        Preserves V_t(z_c), ||grad V_t(z_c)||, singular values of L_j, amplitudes, and distances
        to z_c while destroying directional alignment with the true landscape!
        """
        zc = crossing_state.detach().float().reshape(-1)
        d_dim = int(zc.numel())
        # Haar-distributed orthogonal matrix via QR decomposition
        mat = torch.randn((d_dim, d_dim), device=zc.device, dtype=torch.float32, generator=generator)
        q_mat, r_mat = torch.linalg.qr(mat)
        signs = torch.sign(torch.diag(r_mat))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q_orth = q_mat * signs.unsqueeze(0)

        sham = self.clone()
        new_recs: list[MemoryRecord] = []
        for rec in sham.records:
            mu = rec.center.to(zc.device)
            l_m = rec.factor.to(zc.device)
            mu_rot = zc + (q_orth @ (mu - zc))
            l_rot = q_orth @ l_m
            new_recs.append(
                MemoryRecord(
                    center=mu_rot,
                    factor=l_rot,
                    amplitude0=rec.amplitude0,
                    lifetime=rec.lifetime,
                    birth_step=rec.birth_step,
                    iso_inv_var=rec.iso_inv_var,
                )
            )
        sham.records = new_recs
        return sham


@dataclass(slots=True)
class ExplicitTabuBank:
    """Explicit centroid repulsion V_tabu(z) = sum_j b_j * max(0, 1 - ||z - mu_j||^2 / R_j^2)^3."""

    capacity: int = 8
    radius: float = 0.65
    strength: float = 2.5
    lifetime: float = 48.0
    centers: list[tuple[Tensor, int]] = field(default_factory=list)

    def clone(self) -> ExplicitTabuBank:
        return ExplicitTabuBank(
            capacity=self.capacity,
            radius=self.radius,
            strength=self.strength,
            lifetime=self.lifetime,
            centers=[(c.detach().clone(), step) for c, step in self.centers],
        )

    def deposit(self, center: Tensor, step: int) -> None:
        c_flat = center.detach().float().reshape(-1).clone()
        if len(self.centers) >= self.capacity:
            self.centers.pop(0)
        self.centers.append((c_flat, step))

    def energy_and_grad(self, z: Tensor, step: int) -> tuple[Tensor, Tensor]:
        orig_shape = z.shape
        z_flat = z.detach().float().reshape(orig_shape[0], -1)
        bsz = z_flat.shape[0]
        v_tot = torch.zeros((bsz,), device=z.device, dtype=torch.float32)
        g_tot = torch.zeros_like(z_flat)
        r2 = self.radius * self.radius
        for mu, birth in self.centers:
            decay = math.exp(-float(max(0, step - birth)) / max(self.lifetime, 1e-6))
            b_eff = self.strength * decay
            delta = z_flat - mu.to(z.device).unsqueeze(0)
            q = (delta * delta).sum(dim=-1) / r2
            inside = q < 1.0
            s = (1.0 - q).clamp(min=0.0)
            v_j = b_eff * (s * s * s)
            # d/dz [b * (1 - ||d||^2 / R^2)^3] = -6 * b / R^2 * (1 - q)^2 * d
            coeff = torch.where(inside, -6.0 * b_eff / r2 * (s * s), torch.zeros_like(s))
            v_tot = v_tot + v_j
            g_tot = g_tot + coeff.unsqueeze(-1) * delta
        return v_tot, g_tot.view(orig_shape)
