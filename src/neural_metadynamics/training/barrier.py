"""Counterfactual intervention rollout collector & BarrierGeometryNet trainer.

Trains `BarrierGeometryNet` on REAL paired counterfactual continuations (jump-only vs jump+ridge
memory across probe candidates under coupled noise) so `neural_metadynamics` and
`learned_probe_and_jump` execute genuine learned policies rather than hand-crafted heuristics.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from neural_metadynamics.envs.scene import Scene2D
from neural_metadynamics.inference.budget import OracleBudgetCounter
from neural_metadynamics.inference.memory import AnisotropicMemoryBank
from neural_metadynamics.inference.oracle import InstrumentedEnergyOracle
from neural_metadynamics.inference.probing import run_nonlocal_probes
from neural_metadynamics.inference.solvers import (
    CoordinateAdapter,
    SolverConfig,
    init_solver_state,
    step_solver_once,
)
from neural_metadynamics.model.barrier_net import BarrierGeometryNet


@dataclass(frozen=True, slots=True)
class CounterfactualSample:
    """One stalled state with exact paired counterfactual outcomes across probe candidates."""

    radial_features: Tensor  # [M_dir, R, 4]
    candidate_scalars: Tensor  # [M_dir, 6]
    candidate_mask: Tensor  # [M_dir] bool
    global_context: Tensor  # [4]
    best_dir_idx: int
    best_rad_idx: int
    write_benefit: float  # 1.0 if jump+memory beat jump-only, 0.5 tie (both solved), 0.0 otherwise
    target_solved: float  # 1.0 if best counterfactual solved
    target_return_risk: float  # 1.0 if jump-only stalled/returned without memory
    target_width: float
    target_amp: float
    target_jump_frac: float


@dataclass(frozen=True, slots=True)
class TrainBarrierResult:
    model: BarrierGeometryNet
    num_samples: int
    final_loss: float
    dir_accuracy: float
    checkpoint_sha256: str | None = None


def _short_rollout_eval(
    scene: Scene2D,
    model: nn.Module,
    obs: Tensor,
    mask: Tensor,
    z_start: Tensor,
    mem_bank: AnisotropicMemoryBank | None,
    cfg: SolverConfig,
    coupled_noises: Tensor,
    *,
    steps: int = 36,
) -> tuple[bool, float]:
    """Unconfounded coupled continuation: identical local descent for jump-only vs memory!"""
    budget = OracleBudgetCounter(max_work=float(steps * 3 + 8))
    _, _, c_scale = scene.canonical_frame()
    oracle = InstrumentedEnergyOracle(
        model, obs, mask, budget, canonical_robot_radius=scene.robot_radius * c_scale
    )
    adapter = CoordinateAdapter(
        scene,
        model,
        residual_bound=cfg.residual_bound,
        use_workspace_projection=cfg.use_workspace_projection,
        clearance_eps=cfg.clearance_eps,
    )
    # Identical arm & disabled probing in BOTH branches so ONLY the deposited memory differs!
    eval_cfg = replace(
        cfg,
        opening_probe=False,
        stagnation_window=steps + 10,
        intervention_cooldown=steps + 10,
    )
    st = init_solver_state("heuristic_anisotropic", adapter, oracle, z_start, eval_cfg)
    if mem_bank is not None:
        st.mem_bank = mem_bank.clone()
    gen = torch.Generator(device=z_start.device).manual_seed(17)
    for t in range(steps):
        if st.solved:
            break
        if not step_solver_once(
            st,
            adapter,
            oracle,
            eval_cfg,
            gen=gen,
            max_steps=steps,
            allow_memory_writes=False,
            coupled_noise=coupled_noises[t],
        ):
            break
    return st.solved, st.best_cl


def collect_counterfactual_interventions(
    energy_model: nn.Module,
    train_scenes: list[Scene2D],
    *,
    k_waypoints: int = 8,
    cfg: SolverConfig | None = None,
    max_samples: int = 128,
    stagnation_steps: int = 45,
    rollout_steps: int = 32,
    seed: int = 2026,
    device: torch.device | None = None,
) -> list[CounterfactualSample]:
    """Collect stalled training states and label best probe direction/radius + marginal memory benefit."""
    cfg = cfg or SolverConfig()
    dev = device or torch.device("cpu")
    dtype = next((p.dtype for p in energy_model.parameters() if p.is_floating_point()), torch.float32)
    gen = torch.Generator(device=dev).manual_seed(seed)
    samples: list[CounterfactualSample] = []

    for _s_idx, sc in enumerate(train_scenes):
        if len(samples) >= max_samples:
            break
        obs = torch.tensor(sc.to_canonical_obstacles(), dtype=dtype, device=dev).unsqueeze(0)
        mask = torch.ones((1, sc.obstacles.shape[0]), dtype=torch.bool, device=dev)
        z0 = torch.zeros((1, k_waypoints, 2), dtype=dtype, device=dev)

        # Run base GD to stagnation on this training scene
        b_pre = OracleBudgetCounter(max_work=float(stagnation_steps * 3 + 8))
        o_pre = InstrumentedEnergyOracle(energy_model, obs, mask, b_pre)
        adapter = CoordinateAdapter(
            sc,
            energy_model,
            residual_bound=cfg.residual_bound,
            use_workspace_projection=cfg.use_workspace_projection,
            clearance_eps=cfg.clearance_eps,
        )
        st_pre = init_solver_state("ems_gd", adapter, o_pre, z0, cfg)
        for _ in range(stagnation_steps):
            if st_pre.solved:
                break
            if not step_solver_once(st_pre, adapter, o_pre, cfg, gen=gen, max_steps=stagnation_steps):
                break
        if st_pre.solved:
            continue

        # Probe from the stalled state
        b_pr = OracleBudgetCounter(max_work=512.0)
        o_pr = InstrumentedEnergyOracle(energy_model, obs, mask, b_pr)
        probes = run_nonlocal_probes(
            o_pr,
            st_pre.z,
            lanczos_steps=cfg.lanczos_steps,
            largest_modes=cfg.largest_modes,
            smallest_modes=cfg.smallest_modes,
            random_directions=cfg.random_directions,
            base_radii=cfg.probe_radii,
            residual_bound=cfg.residual_bound,
            scale_radii_by_sqrt_k=cfg.scale_radii_by_sqrt_k,
            project_fn=adapter.project,
            generator=gen,
        )
        if not probes.has_probes or probes.probe_energies.numel() == 0:
            continue

        m_dir, r_cnt = probes.probe_energies.shape
        coupled = torch.randn((rollout_steps, 1, k_waypoints, 2), device=dev, dtype=dtype, generator=gen)

        # Rank top-6 (dir, rad) probe candidates by post-barrier drop and evaluate true counterfactual outcomes
        delta_e = probes.probe_energies - probes.base_energy
        heuristic_score = -delta_e + 0.05 * probes.radii.view(1, r_cnt)
        flat_order = torch.argsort(heuristic_score.reshape(-1), descending=True).tolist()
        eval_pairs = [divmod(idx, r_cnt) for idx in flat_order[: min(6, len(flat_order))]]

        best_d, best_r = eval_pairs[0]
        best_val = (-1, -1e9)
        best_jump_solved = False
        best_jump_cl = -1e9

        for d_i, r_i in eval_pairs:
            cand_z = probes.probe_points[d_i, r_i].unsqueeze(0)
            ok_j, cl_j = _short_rollout_eval(
                sc, energy_model, obs, mask, cand_z, None, cfg, coupled, steps=rollout_steps
            )
            key = (1 if ok_j else 0, cl_j)
            if key > best_val:
                best_val = key
                best_d, best_r = d_i, r_i
                best_jump_solved = ok_j
                best_jump_cl = cl_j

        # Counterfactual write-benefit test: IDENTICAL starting state & noise for jump vs memory!
        v_esc = probes.signed_directions[best_d]
        r_esc = float(probes.radii[best_r].item())
        sigma_esc = max(0.05, 0.437 * r_esc)
        barrier_h = float(delta_e[best_d].max().clamp(min=0.05).item())
        amp_t = min(3.5, max(0.4, 1.25 * barrier_h))
        mem = AnisotropicMemoryBank(
            capacity=cfg.memory_capacity, geometry="low_rank_ridge", max_force=cfg.force_cap
        )
        mem.deposit(
            st_pre.z,
            (v_esc / sigma_esc).unsqueeze(-1),
            amp_t,
            cfg.lifetime_scale,
            0,
            route_tangent=v_esc,
        )
        z_shared_start = probes.probe_points[best_d, best_r].unsqueeze(0)
        ok_m, cl_m = _short_rollout_eval(
            sc, energy_model, obs, mask, z_shared_start, mem, cfg, coupled, steps=rollout_steps
        )

        if (ok_m and not best_jump_solved) or (ok_m == best_jump_solved and cl_m > best_jump_cl + 0.01):
            write_benefit = 1.0
        elif ok_m and best_jump_solved:
            write_benefit = 0.5
        else:
            write_benefit = 0.0

        g_rms = float(probes.base_grad.norm().item()) / float((k_waypoints * 2) ** 0.5)
        g_ctx = torch.tensor([0.75, 0.0, min(5.0, g_rms), 1.0], dtype=torch.float32)

        samples.append(
            CounterfactualSample(
                radial_features=probes.radial_features[0].detach().cpu().float(),
                candidate_scalars=probes.candidate_scalars[0].detach().cpu().float(),
                candidate_mask=probes.candidate_mask[0].detach().cpu(),
                global_context=g_ctx,
                best_dir_idx=best_d,
                best_rad_idx=best_r,
                write_benefit=write_benefit,
                target_solved=1.0 if (best_jump_solved or ok_m) else 0.0,
                target_return_risk=0.0 if best_jump_solved else 1.0,
                target_width=float(min(0.50, max(0.04, sigma_esc))),
                target_amp=amp_t,
                target_jump_frac=0.85 if best_jump_solved else 0.65,
            )
        )
    return samples


def train_barrier_geometry_net(
    samples: list[CounterfactualSample],
    *,
    num_radii: int = 4,
    hidden: int = 64,
    rank: int = 2,
    epochs: int = 60,
    lr: float = 2e-3,
    seed: int = 2026,
    device: torch.device | None = None,
    checkpoint_path: Path | None = None,
) -> TrainBarrierResult:
    """Train BarrierGeometryNet on counterfactual rollout labels (direction, radius, write gate, geometry)."""
    if not samples:
        raise ValueError("Cannot train BarrierGeometryNet on 0 counterfactual samples.")
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)
    net = BarrierGeometryNet(num_radii=num_radii, hidden=hidden, rank=rank).to(dev).float()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)

    # Pad candidate dimension M_dir across samples cleanly
    max_m = max(int(s.radial_features.shape[0]) for s in samples)
    n_s = len(samples)
    rf = torch.zeros((n_s, max_m, num_radii, 4), device=dev, dtype=torch.float32)
    cs = torch.zeros((n_s, max_m, 6), device=dev, dtype=torch.float32)
    cm = torch.zeros((n_s, max_m), device=dev, dtype=torch.bool)
    gc = torch.stack([s.global_context for s in samples], dim=0).to(dev)
    y_dir = torch.tensor([s.best_dir_idx for s in samples], device=dev, dtype=torch.long)
    y_rad = torch.tensor([s.best_rad_idx for s in samples], device=dev, dtype=torch.long)
    y_wb = torch.tensor([s.write_benefit for s in samples], device=dev, dtype=torch.float32)
    y_sol = torch.tensor([s.target_solved for s in samples], device=dev, dtype=torch.float32)
    y_ret = torch.tensor([s.target_return_risk for s in samples], device=dev, dtype=torch.float32)
    y_wid = torch.tensor([s.target_width for s in samples], device=dev, dtype=torch.float32)
    y_amp = torch.tensor([s.target_amp for s in samples], device=dev, dtype=torch.float32)
    y_jf = torch.tensor([s.target_jump_frac for s in samples], device=dev, dtype=torch.float32)

    for i, s in enumerate(samples):
        m = int(s.radial_features.shape[0])
        r = min(num_radii, int(s.radial_features.shape[1]))
        rf[i, :m, :r] = s.radial_features[:, :r].to(dev)
        cs[i, :m] = s.candidate_scalars.to(dev)
        cm[i, :m] = s.candidate_mask.to(dev)

    final_loss = 0.0
    for _ in range(epochs):
        net.train()
        opt.zero_grad(set_to_none=True)
        pred = net(rf, cs, global_context=gc, cand_mask=cm)
        l_dir = F.cross_entropy(pred.direction_logits, y_dir)
        chosen_r_logits = pred.radius_logits[torch.arange(n_s, device=dev), y_dir]
        l_rad = F.cross_entropy(chosen_r_logits, y_rad)
        l_write = F.binary_cross_entropy_with_logits(pred.write_logit, y_wb)
        l_sol = F.binary_cross_entropy_with_logits(pred.success_logit, y_sol)
        l_ret = F.binary_cross_entropy_with_logits(pred.return_risk_logit, y_ret)
        # Supervise ALL deployed heads (incl. basis_weights [B, M, rank], all rank widths, and lifetime!)
        target_basis = F.one_hot(y_dir, num_classes=max_m).float()  # [B, M]
        l_basis = (pred.basis_weights[:, :, 0] - target_basis).square().mean()
        if pred.basis_weights.shape[2] > 1:
            l_basis = l_basis + 0.25 * (pred.basis_weights[:, :, 1:].square().mean())
        y_life = torch.where(y_wb > 0.5, torch.full_like(y_wb, 48.0), torch.full_like(y_wb, 16.0))
        l_life = ((pred.lifetime - y_life) / 48.0).square().mean()
        l_wid = (pred.widths[:, 0] - y_wid).square().mean()
        if pred.widths.shape[1] > 1:
            l_wid = l_wid + 0.25 * (pred.widths[:, 1:] - y_wid.unsqueeze(-1) * 1.5).square().mean()
        l_geom = (
            l_wid
            + 0.25 * (pred.amplitude - y_amp).square().mean()
            + (pred.jump_fraction - y_jf).square().mean()
            + 0.5 * l_basis
            + 0.25 * l_life
        )
        loss = l_dir + l_rad + 0.5 * l_write + 0.5 * l_sol + 0.5 * l_ret + 0.25 * l_geom
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.detach().item())

    net.eval()
    with torch.no_grad():
        pred = net(rf, cs, global_context=gc, cand_mask=cm)
        acc = float((pred.direction_logits.argmax(dim=-1) == y_dir).float().mean().item())

    ckpt_sha: str | None = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "state_dict": net.state_dict(),
                "num_radii": num_radii,
                "hidden": hidden,
                "rank": rank,
                "num_samples": n_s,
                "dir_accuracy": acc,
            },
            tmp,
        )
        os.replace(tmp, checkpoint_path)
        h = hashlib.sha256()
        h.update(checkpoint_path.read_bytes())
        ckpt_sha = h.hexdigest()

    return TrainBarrierResult(
        model=net,
        num_samples=n_s,
        final_loss=final_loss,
        dir_accuracy=acc,
        checkpoint_sha256=ckpt_sha,
    )
