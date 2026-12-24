"""Anisotropic low-rank ridge / localized / isotropic plastic memory bank, Sham controls, and Tabu.

Matches docs/MATHEMATICAL_MODEL.md Theorem 1.4 & Theorem 2:
- Default `low_rank_ridge`: A_j = L_j L_j^T (strictly rank-r, guaranteeing n_-(H_new) <= n_-(H) + r).
- `localized_low_rank`: exact protocol formula A_j = sigma_perp^-2 I + U diag(sigma_k^-2 - sigma_perp^-2) U^T.
- `isotropic`: pure scalar precision A_j = sigma^-2 I (no extra perpendicular term).
- Removes tail clamp mismatch between scalar energy and analytic gradient.
- Supports BOTH Sham controls:
    1. `make_sham_rotated`: orthogonal rotation of (mu_j, L_j) around crossing state z_c.
    2. `make_sham_local_L_rotated`: keeps exact center mu_j fixed, rotates ONLY L_j.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, cast

import torch
from torch import Tensor

MemoryGeometry = Literal["low_rank_ridge", "localized_low_rank", "isotropic"]
RetentionMode = Literal["exponential", "constant", "adaptive", "fisher_adaptive", "sign_gate"]


@dataclass(slots=True)
class MemoryRecord:
    """Single Gaussian bias record deposited at stagnation with dynamic retention lambda_j(t)."""

    center: Tensor  # [D]
    basis: Tensor  # [D, r] orthonormal columns U_j (empty [D, 0] for isotropic)
    diag_delta: Tensor  # [r] precision excess (sigma_k^-2 - iso_inv_var)
    amplitude0: float
    lifetime: float
    birth_step: int
    iso_inv_var: float = 0.0  # sigma_perp^-2 (>0 for localized/isotropic, 0 for pure low_rank_ridge)
    retention: float = 1.0  # dynamic online retention coefficient lambda_j(t) in [0, 1]
    birth_energy: float = 0.0  # frozen energy E_theta(mu_j) at deposition
    last_distance: float = 0.0  # previous Mahalanobis/RMS distance
    fisher_ema: float = 0.0  # route-event Fisher info I_j = p(1-p) g_j^2 >= 0
    fisher_grad_ema: float = 0.0  # signed route-event sensitivity g_j = beta(<B>_nu- - <B>_nu+)
    constant_amplitude: bool = False  # if True, B_j uses A_j^0 without preset exponential decay
    route_tangent: Tensor | None = None  # [D] unit escape tangent t_hat for Theorem 2.5 sign gate

    def base_amplitude(self, step: int) -> float:
        if self.constant_amplitude:
            return self.amplitude0
        age = max(0, step - self.birth_step)
        return self.amplitude0 * math.exp(-float(age) / max(self.lifetime, 1e-6))

    def current_amplitude(self, step: int) -> float:
        return max(0.0, min(1.0, self.retention)) * self.base_amplitude(step)

    def max_precision_eig(self) -> float:
        top = self.iso_inv_var
        if self.diag_delta.numel() > 0:
            top = max(top, float((self.iso_inv_var + self.diag_delta).max().item()))
        return max(0.0, top)

    def clone(self) -> MemoryRecord:
        return MemoryRecord(
            center=self.center.detach().clone(),
            basis=self.basis.detach().clone(),
            diag_delta=self.diag_delta.detach().clone(),
            amplitude0=self.amplitude0,
            lifetime=self.lifetime,
            birth_step=self.birth_step,
            iso_inv_var=self.iso_inv_var,
            retention=self.retention,
            birth_energy=self.birth_energy,
            last_distance=self.last_distance,
            fisher_ema=self.fisher_ema,
            fisher_grad_ema=self.fisher_grad_ema,
            constant_amplitude=self.constant_amplitude,
            route_tangent=None if self.route_tangent is None else self.route_tangent.detach().clone(),
        )


def _orthonormal_factor_decompose(
    factor: Tensor, iso_inv: float
) -> tuple[Tensor, Tensor]:
    """Decompose precision factor L [D, r] (L L^T = U diag(s^2) U^T) into (U [D, r'], s^2 - iso_inv)."""
    if factor.ndim == 1:
        factor = factor.unsqueeze(-1)
    if factor.numel() == 0:
        return (
            torch.zeros((factor.shape[0], 0), device=factor.device, dtype=factor.dtype),
            torch.zeros((0,), device=factor.device, dtype=factor.dtype),
        )
    # Fast path for rank-1 factor (avoids SVD overhead!)
    if factor.shape[1] == 1:
        col = factor[:, 0]
        nrm = col.norm()
        if float(nrm.item()) <= 1e-8:
            return (
                torch.zeros((factor.shape[0], 0), device=factor.device, dtype=factor.dtype),
                torch.zeros((0,), device=factor.device, dtype=factor.dtype),
            )
        u = (col / nrm).unsqueeze(-1)
        eig = (nrm * nrm) - iso_inv
        return u, eig.unsqueeze(0)

    # General low-rank SVD: L = U diag(S) V^T -> L L^T = U diag(S^2) U^T
    u_mat, s_vals, _ = torch.linalg.svd(factor, full_matrices=False)
    valid = s_vals > 1e-7
    if not bool(valid.any()):
        return (
            torch.zeros((factor.shape[0], 0), device=factor.device, dtype=factor.dtype),
            torch.zeros((0,), device=factor.device, dtype=factor.dtype),
        )
    u_keep = u_mat[:, valid]
    eigs = s_vals[valid].square() - iso_inv
    return u_keep, eigs


@dataclass(slots=True)
class AnisotropicMemoryBank:
    """Plastic memory V_t(z) = sum_j lambda_j(t) * B_j(z, t) with optional online adaptive forgetting."""

    capacity: int = 8
    geometry: MemoryGeometry = "low_rank_ridge"
    perp_width: float = 0.75
    max_amplitude: float = 4.0
    max_force: float = 8.0
    well_tempered_bias: float = 2.0
    retention_mode: RetentionMode = "exponential"
    fisher_beta: float = 2.0
    fisher_damping: float = 0.25
    forget_lr: float = 0.08
    dist_threshold: float = 0.45
    records: list[MemoryRecord] = field(default_factory=list)
    gate_eval_count: int = 0
    gate_closed_count: int = 0

    def gate_closed_fraction(self) -> float:
        return (
            float(self.gate_closed_count) / float(self.gate_eval_count)
            if self.gate_eval_count > 0
            else 0.0
        )

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        if self.perp_width <= 0.0 or not math.isfinite(self.perp_width):
            raise ValueError(f"perp_width must be finite > 0, got {self.perp_width}")

    def clone(self) -> AnisotropicMemoryBank:
        return AnisotropicMemoryBank(
            capacity=self.capacity,
            geometry=self.geometry,
            perp_width=self.perp_width,
            max_amplitude=self.max_amplitude,
            max_force=self.max_force,
            well_tempered_bias=self.well_tempered_bias,
            retention_mode=self.retention_mode,
            fisher_beta=self.fisher_beta,
            fisher_damping=self.fisher_damping,
            forget_lr=self.forget_lr,
            dist_threshold=self.dist_threshold,
            records=[r.clone() for r in self.records],
            gate_eval_count=self.gate_eval_count,
            gate_closed_count=self.gate_closed_count,
        )

    def set_retention_mode(self, mode: RetentionMode, *, rebase_step: int | None = None) -> None:
        """Switch online retention policy across all records, optionally rebasing amplitude at fork."""
        self.retention_mode = mode
        use_const = mode in ("constant", "adaptive", "fisher_adaptive", "sign_gate")
        for rec in self.records:
            if rebase_step is not None:
                # Preserve exact instantaneous amplitude at crossing instant (fixes fork jump confound!)
                rec.amplitude0 = rec.current_amplitude(rebase_step)
                rec.birth_step = rebase_step
                rec.retention = 1.0
            rec.constant_amplitude = use_const

    def clear(self) -> None:
        self.records.clear()

    def deposit(
        self,
        center: Tensor,
        factor: Tensor | None,
        amplitude: float,
        lifetime: float,
        step: int,
        *,
        iso_width: float | None = None,
        use_well_tempered: bool = True,
        birth_energy: float = 0.0,
        route_tangent: Tensor | None = None,
    ) -> MemoryRecord:
        """Deposit a bounded, well-tempered Gaussian bias record with aggregate force guarantee."""
        if not (math.isfinite(amplitude) and math.isfinite(lifetime)):
            raise ValueError("Non-finite amplitude or lifetime in memory deposit")
        c_flat = center.detach().float().reshape(-1).clone()
        d_dim = int(c_flat.numel())

        if self.geometry == "isotropic":
            w = iso_width if iso_width is not None else self.perp_width
            if w <= 0.0:
                raise ValueError("iso_width must be > 0")
            iso_inv = 1.0 / (w * w)
            basis = torch.zeros((d_dim, 0), device=c_flat.device, dtype=torch.float32)
            diag_delta = torch.zeros((0,), device=c_flat.device, dtype=torch.float32)
        else:
            if factor is None:
                raise ValueError(f"factor is required for geometry={self.geometry!r}")
            l_mat = factor.detach().float().clone()
            iso_inv = (1.0 / (self.perp_width * self.perp_width)) if self.geometry == "localized_low_rank" else 0.0
            basis, diag_delta = _orthonormal_factor_decompose(l_mat, iso_inv)
            if self.geometry == "localized_low_rank" and diag_delta.numel() > 0:
                # Guarantee A_j stays strictly positive semi-definite: iso_inv + diag_delta >= 0
                diag_delta = diag_delta.clamp(min=-0.99 * iso_inv)

        a_eff = max(0.0, float(amplitude))
        if use_well_tempered and self.records and self.well_tempered_bias > 0.0:
            v_here, _ = self.energy_and_grad(c_flat.unsqueeze(0), step)
            a_eff *= math.exp(-float(v_here[0].item()) / self.well_tempered_bias)
        a_eff = min(a_eff, self.max_amplitude)

        # Enforce aggregate force envelope: sum_j sup ||grad V_j|| <= max_force
        if self.max_force > 0.0:
            per_rec_cap = self.max_force / float(max(1, self.capacity))
            top_eig = iso_inv
            if diag_delta.numel() > 0:
                top_eig = max(top_eig, float((iso_inv + diag_delta).max().item()))
            a_norm_sqrt = math.sqrt(max(0.0, top_eig))
            if a_norm_sqrt > 1e-8:
                a_cap = per_rec_cap * math.sqrt(math.e) / a_norm_sqrt
                a_eff = min(a_eff, a_cap)

        t_hat: Tensor | None = None
        if route_tangent is not None:
            tf = route_tangent.detach().float().reshape(-1)
            tn = float(tf.norm().item())
            if tn > 1e-8:
                t_hat = (tf / tn).clone()
        elif basis.numel() > 0:
            t_hat = basis[:, 0].detach().float().clone()

        rec = MemoryRecord(
            center=c_flat,
            basis=basis,
            diag_delta=diag_delta,
            amplitude0=max(0.0, a_eff),
            lifetime=max(1.0, float(lifetime)),
            birth_step=step,
            iso_inv_var=iso_inv,
            retention=1.0,
            birth_energy=float(birth_energy),
            last_distance=0.0,
            fisher_ema=0.0,
            constant_amplitude=self.retention_mode in ("constant", "adaptive", "fisher_adaptive", "sign_gate"),
            route_tangent=t_hat,
        )
        if len(self.records) >= self.capacity:
            evict_idx = min(
                range(len(self.records)),
                key=lambda i: (self.records[i].current_amplitude(step), self.records[i].birth_step, i),
            )
            self.records[evict_idx] = rec
        else:
            self.records.append(rec)
        return rec

    def _eval_record_basis(
        self, rec: MemoryRecord, z_flat: Tensor, step: int
    ) -> tuple[Tensor, Tensor]:
        """Evaluate unweighted basis B_j(z, t) [B] and grad_z B_j(z, t) [B, D] for one record."""
        bsz = z_flat.shape[0]
        dtype = z_flat.dtype
        base_a = rec.base_amplitude(step)
        if base_a <= 1e-12:
            return (
                torch.zeros((bsz,), device=z_flat.device, dtype=dtype),
                torch.zeros_like(z_flat),
            )
        mu = rec.center.to(device=z_flat.device, dtype=dtype)
        delta = z_flat - mu.unsqueeze(0)  # [B, D]
        quad = torch.zeros((bsz,), device=z_flat.device, dtype=dtype)
        a_delta = torch.zeros_like(delta)

        if rec.iso_inv_var > 0.0:
            quad = quad + rec.iso_inv_var * (delta * delta).sum(dim=-1)
            a_delta = a_delta + rec.iso_inv_var * delta

        if rec.basis.numel() > 0:
            u_mat = rec.basis.to(device=z_flat.device, dtype=dtype)  # [D, r]
            d_eig = rec.diag_delta.to(device=z_flat.device, dtype=dtype)  # [r]
            proj = delta @ u_mat  # [B, r]
            weighted = proj * d_eig.unsqueeze(0)  # [B, r]
            quad = quad + (proj * weighted).sum(dim=-1)
            a_delta = a_delta + weighted @ u_mat.T

        b_j = base_a * torch.exp(-0.5 * quad.clamp(min=0.0))
        g_j = -b_j.unsqueeze(-1) * a_delta
        return b_j, g_j

    def update_fisher_from_samples(
        self,
        samples_z: Tensor,
        sample_eff_energies: Tensor,
        step: int,
        *,
        ema_decay: float = 0.35,
        record_indices: list[int] | None = None,
        current_z: Tensor | None = None,
    ) -> list[float]:
        """Compute empirical route-event & ridge-tilted Fisher sensitivity from probe/history samples.

        Fixes Round-3 Opus & Astra audit findings:
        - Uses ridge-tilted weights nu proportional to exp(+beta F) (measuring barrier sensitivity,
          not well-bottom collapse) with centered variance and ESS >= 3 guard.
        - Supports updating ONLY newly deposited `record_indices` without resetting older EMAs!
        - Uses existing probe/trajectory energy evaluations with ZERO additional Transformer calls.
        """
        if not self.records or samples_z.numel() == 0:
            return []
        z_flat = samples_z.detach().float().reshape(-1, self.records[0].center.numel())
        e_vec = sample_eff_energies.detach().float().reshape(-1)
        if z_flat.shape[0] != e_vec.shape[0]:
            raise ValueError(
                f"Mismatched sample counts: samples_z has {z_flat.shape[0]} rows vs energies {e_vec.shape[0]}"
            )
        if z_flat.shape[0] < 2:
            return [r.fisher_ema for r in self.records]

        # Ridge-tilted weights nu proportional to exp(+beta * (F - max F)) (exact saddle/barrier tilt!)
        logits = self.fisher_beta * (e_vec - e_vec.max())
        weights = torch.softmax(logits.clamp(min=-40.0, max=40.0), dim=0)
        ess = 1.0 / max(float((weights * weights).sum().item()), 1e-12)
        beta2 = self.fisher_beta * self.fisher_beta
        z_cur_flat = None if current_z is None else current_z.detach().float().reshape(1, -1)

        target_indices = record_indices if record_indices is not None else list(range(len(self.records)))
        out: list[float] = []
        for idx in target_indices:
            rec = self.records[idx]
            if ess < 3.0 and rec.fisher_ema > 0.0:
                out.append(rec.fisher_ema)
                continue
            b_vals, _ = self._eval_record_basis(rec, z_flat, step)
            mean_b = float((weights * b_vals).sum().item())
            # Numerically stable centered weighted variance
            var_b = float((weights * (b_vals - mean_b).square()).sum().item())
            fisher_now = beta2 * max(0.0, var_b)

            # Route-event Fisher sensitivity update (SINGLE writer rule: stores g_j & I_j only;
            # adapt_retentions() is the sole writer to rec.retention!)
            g_event = 0.0
            if (
                self.retention_mode == "fisher_adaptive"
                and rec.route_tangent is not None
                and z_cur_flat is not None
                and ess >= 3.0
            ):
                t_hat = rec.route_tangent.to(device=z_flat.device, dtype=torch.float32)
                s_proj = (z_flat - z_cur_flat) @ t_hat  # < 0 toward trap, >= 0 forward
                neg_mask = s_proj < 0.0
                pos_mask = ~neg_mask
                if bool(neg_mask.any()) and bool(pos_mask.any()):
                    w_neg = weights * neg_mask.float()
                    w_pos = weights * pos_mask.float()
                    z_neg = float(w_neg.sum().item())
                    z_pos = float(w_pos.sum().item())
                    if z_neg > 1e-6 and z_pos > 1e-6:
                        p_succ = z_neg / (z_neg + z_pos)
                        b_neg = float(((w_neg / z_neg) * b_vals).sum().item())
                        b_pos = float(((w_pos / z_pos) * b_vals).sum().item())
                        g_event = self.fisher_beta * (b_neg - b_pos)
                        i_event = max(0.0, p_succ * (1.0 - p_succ) * g_event * g_event)
                        fisher_now = max(fisher_now, i_event)

            if rec.fisher_ema <= 0.0 or ema_decay <= 0.0:
                rec.fisher_ema = fisher_now
                rec.fisher_grad_ema = g_event
            else:
                rec.fisher_ema = ema_decay * rec.fisher_ema + (1.0 - ema_decay) * fisher_now
                rec.fisher_grad_ema = ema_decay * rec.fisher_grad_ema + (1.0 - ema_decay) * g_event
            out.append(rec.fisher_ema)
        return out

    def adapt_retentions(
        self,
        z: Tensor,
        grad_e: Tensor,
        energy_e: float,
        step: int,
    ) -> list[float]:
        """Online adaptive forgetting lambda_j(t) in [0, 1] implementing Theorem 2.5 (H3).

        Sole writer to `rec.retention` per step; logs `gate_eval_count` and `gate_closed_count`
        as a manipulation check.
        """
        if self.retention_mode not in ("adaptive", "fisher_adaptive", "sign_gate") or not self.records:
            return [r.retention for r in self.records]

        z_flat = z.detach().float().reshape(1, -1)
        _ = grad_e, energy_e
        updated: list[float] = []

        for rec in self.records:
            _, g_bj = self._eval_record_basis(rec, z_flat, step)
            f_mem = -g_bj[0]  # repulsive force -grad B_j(z)
            mu = rec.center.to(device=z_flat.device, dtype=torch.float32)
            t_hat = rec.route_tangent
            if t_hat is None:
                disp = z_flat[0] - mu
                dn = float(disp.norm().item())
                t_hat = disp / dn if dn > 1e-8 else None
            else:
                t_hat = t_hat.to(device=z_flat.device, dtype=torch.float32)

            proj_force = float(torch.dot(f_mem, t_hat).item()) if t_hat is not None else 1.0
            self.gate_eval_count += 1

            if self.retention_mode in ("sign_gate", "adaptive"):
                # Exact Theorem 2.5(i) directional sign gate: retain iff memory pushes forward!
                if proj_force >= 0.0:
                    rec.retention = 1.0
                else:
                    rec.retention = 0.0
                    self.gate_closed_count += 1
            else:
                # fisher_adaptive: SINGLE logit-space sensitivity-braked update per step
                lam_c = max(0.02, min(0.98, rec.retention))
                logit_lam = math.log(lam_c / (1.0 - lam_c))
                eps_d = max(self.fisher_damping, 1e-4)
                if abs(rec.fisher_grad_ema) > 1e-6:
                    drive = rec.fisher_grad_ema / (max(0.0, rec.fisher_ema) + eps_d)
                else:
                    brake = math.sqrt(eps_d / (max(0.0, rec.fisher_ema) + eps_d))
                    drive = brake * (1.0 if proj_force >= 0.0 else -1.0)
                step_logit = max(-1.0, min(1.0, self.forget_lr * drive))
                new_logit = max(-3.89, min(3.89, logit_lam + step_logit))
                rec.retention = 1.0 / (1.0 + math.exp(-new_logit))
                if rec.retention < 0.5:
                    self.gate_closed_count += 1

            rec.last_distance = float((z_flat[0] - mu).norm().item()) / math.sqrt(float(z_flat.shape[1]))
            updated.append(rec.retention)
        return updated

    def energy_and_grad(self, z: Tensor, step: int) -> tuple[Tensor, Tensor]:
        """Exact analytic V_t(z) [B] and grad_z V_t(z) (with Theorem 2.5 tangent projection in sign_gate)."""
        orig_shape = z.shape
        dtype = z.dtype if z.dtype in (torch.float32, torch.float64) else torch.float32
        z_flat = z.detach().to(dtype=dtype).reshape(orig_shape[0], -1)  # [B, D]
        bsz = z_flat.shape[0]
        v_tot = torch.zeros((bsz,), device=z.device, dtype=dtype)
        g_tot = torch.zeros_like(z_flat)

        for rec in self.records:
            a_t = rec.current_amplitude(step)
            if a_t <= 1e-12:
                continue
            mu = rec.center.to(device=z.device, dtype=dtype)
            delta = z_flat - mu.unsqueeze(0)  # [B, D]
            quad = torch.zeros((bsz,), device=z.device, dtype=dtype)
            a_delta = torch.zeros_like(delta)

            if rec.iso_inv_var > 0.0:
                quad = quad + rec.iso_inv_var * (delta * delta).sum(dim=-1)
                a_delta = a_delta + rec.iso_inv_var * delta

            if rec.basis.numel() > 0:
                u_mat = rec.basis.to(device=z.device, dtype=dtype)  # [D, r]
                d_eig = rec.diag_delta.to(device=z.device, dtype=dtype)  # [r]
                proj = delta @ u_mat  # [B, r]
                weighted = proj * d_eig.unsqueeze(0)  # [B, r]
                quad = quad + (proj * weighted).sum(dim=-1)
                a_delta = a_delta + weighted @ u_mat.T

            v_j = a_t * torch.exp(-0.5 * quad.clamp(min=0.0))
            g_j = -v_j.unsqueeze(-1) * a_delta

            # In sign_gate / adaptive mode, project memory force onto route tangent t_hat so
            # zero transverse corridor push occurs (Theorem 2(v) + Theorem 2.5(i))!
            if self.retention_mode in ("sign_gate", "adaptive") and rec.route_tangent is not None:
                t_hat = rec.route_tangent.to(device=z.device, dtype=dtype).unsqueeze(0)  # [1, D]
                f_j = -g_j  # repulsive force
                proj_f = (f_j * t_hat).sum(dim=-1, keepdim=True).clamp(min=0.0)
                g_j = -(proj_f * t_hat)

            v_tot = v_tot + v_j
            g_tot = g_tot + g_j

        return v_tot, g_tot.view(orig_shape)

    def _sample_haar_orthogonal(
        self, d_dim: int, device: torch.device, generator: torch.Generator | None
    ) -> Tensor:
        mat = torch.randn((d_dim, d_dim), device=device, dtype=torch.float32, generator=generator)
        q_mat, r_mat = torch.linalg.qr(mat)
        signs = torch.sign(torch.diag(r_mat))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return cast(Tensor, (q_mat * signs.unsqueeze(0)).contiguous())

    def make_sham_rotated(
        self, crossing_state: Tensor, *, generator: torch.Generator | None = None
    ) -> AnisotropicMemoryBank:
        """Sham Control 1: rotate stored (mu_j, U_j) around z_c by Haar Q in O(D).

        Preserves V_t(z_c), ||grad V_t(z_c)||, precision eigenvalues, amplitudes, and ||mu_j - z_c||.
        """
        zc = crossing_state.detach().float().reshape(-1)
        q_orth = self._sample_haar_orthogonal(int(zc.numel()), zc.device, generator)
        sham = self.clone()
        new_recs: list[MemoryRecord] = []
        for rec in sham.records:
            mu = rec.center.to(zc.device)
            u_m = rec.basis.to(zc.device)
            mu_rot = zc + (q_orth @ (mu - zc))
            u_rot = (q_orth @ u_m) if u_m.numel() > 0 else u_m.clone()
            new_recs.append(
                MemoryRecord(
                    center=mu_rot,
                    basis=u_rot,
                    diag_delta=rec.diag_delta.clone(),
                    amplitude0=rec.amplitude0,
                    lifetime=rec.lifetime,
                    birth_step=rec.birth_step,
                    iso_inv_var=rec.iso_inv_var,
                    retention=rec.retention,
                    birth_energy=rec.birth_energy,
                    last_distance=rec.last_distance,
                    fisher_ema=rec.fisher_ema,
                    constant_amplitude=rec.constant_amplitude,
                    route_tangent=None if rec.route_tangent is None else (q_orth @ rec.route_tangent.to(zc.device)),
                )
            )
        sham.records = new_recs
        return sham

    def make_sham_local_L_rotated(
        self, crossing_state: Tensor, *, generator: torch.Generator | None = None
    ) -> AnisotropicMemoryBank:
        """Sham Control 2 (Opus M20): keep exact centers mu_j fixed, rotate ONLY ridge axes U_j."""
        zc = crossing_state.detach().float().reshape(-1)
        q_orth = self._sample_haar_orthogonal(int(zc.numel()), zc.device, generator)
        sham = self.clone()
        new_recs: list[MemoryRecord] = []
        for rec in sham.records:
            u_m = rec.basis.to(zc.device)
            u_rot = (q_orth @ u_m) if u_m.numel() > 0 else u_m.clone()
            new_recs.append(
                MemoryRecord(
                    center=rec.center.clone(),
                    basis=u_rot,
                    diag_delta=rec.diag_delta.clone(),
                    amplitude0=rec.amplitude0,
                    lifetime=rec.lifetime,
                    birth_step=rec.birth_step,
                    iso_inv_var=rec.iso_inv_var,
                    retention=rec.retention,
                    birth_energy=rec.birth_energy,
                    last_distance=rec.last_distance,
                    fisher_ema=rec.fisher_ema,
                    constant_amplitude=rec.constant_amplitude,
                    route_tangent=None if rec.route_tangent is None else (q_orth @ rec.route_tangent.to(zc.device)),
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
            # Match AnisotropicMemoryBank deterministic eviction (oldest/weakest first)
            evict_idx = min(
                range(len(self.centers)),
                key=lambda i: (math.exp(-float(max(0, step - self.centers[i][1])) / max(self.lifetime, 1e-6)), self.centers[i][1], i),
            )
            self.centers[evict_idx] = (c_flat, step)
        else:
            self.centers.append((c_flat, step))

    def energy_and_grad(self, z: Tensor, step: int) -> tuple[Tensor, Tensor]:
        orig_shape = z.shape
        dtype = z.dtype if z.dtype in (torch.float32, torch.float64) else torch.float32
        z_flat = z.detach().to(dtype=dtype).reshape(orig_shape[0], -1)
        bsz = z_flat.shape[0]
        v_tot = torch.zeros((bsz,), device=z.device, dtype=dtype)
        g_tot = torch.zeros_like(z_flat)
        r2 = self.radius * self.radius
        for mu, birth in self.centers:
            decay = math.exp(-float(max(0, step - birth)) / max(self.lifetime, 1e-6))
            b_eff = self.strength * decay
            delta = z_flat - mu.to(device=z.device, dtype=dtype).unsqueeze(0)
            q = (delta * delta).sum(dim=-1) / r2
            inside = q < 1.0
            s = (1.0 - q).clamp(min=0.0)
            v_j = b_eff * (s * s * s)
            coeff = torch.where(inside, -6.0 * b_eff / r2 * (s * s), torch.zeros_like(s))
            v_tot = v_tot + v_j
            g_tot = g_tot + coeff.unsqueeze(-1) * delta
        return v_tot, g_tot.view(orig_shape)
