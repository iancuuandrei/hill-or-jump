"""High-throughput CUDA-Graph EqM + EMS Energy Transformer trainer with resumable checkpoints."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from neural_metadynamics.data.generate import TrajectoryDataset
from neural_metadynamics.losses.eqm_loss import EqMLossConfig, compute_eqm_ems_loss
from neural_metadynamics.model.energy_transformer import EnergyTransformer


@dataclass(frozen=True, slots=True)
class TrainEnergyConfig:
    steps: int = 500
    batch_size: int = 32
    microbatch_size: int | None = None
    lr: float = 2e-4
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    warmup_fraction: float = 0.05
    min_lr_ratio: float = 0.1
    val_interval: int = 100
    checkpoint_interval: int = 1000
    seed: int = 13
    use_cuda_graphs: bool = True
    root_uniform_sampling: bool = True
    select_best_on_val: bool = True
    loss_cfg: EqMLossConfig = EqMLossConfig()


@dataclass(frozen=True, slots=True)
class TrainEnergyResult:
    model: EnergyTransformer
    ema_model: EnergyTransformer
    train_losses: list[float]
    val_losses: list[tuple[int, float]]
    final_val_loss: float | None
    best_val_loss: float | None
    best_step: int
    steps_per_sec: float
    used_cuda_graphs: bool
    checkpoint_sha256: str | None = None


def _compute_lr_mult(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))


def _compute_ema_decay(step: int, target_decay: float) -> float:
    """Warmup EMA decay so short runs (smoke/dev) do not stay frozen near random initialization."""
    return min(target_decay, float(step + 1) / float(step + 10))


def _foreach_ema_update(ema_params: Sequence[Tensor], model_params: Sequence[Tensor], decay: float) -> None:
    with torch.no_grad():
        torch._foreach_mul_(list(ema_params), decay)
        torch._foreach_add_(list(ema_params), list(model_params), alpha=1.0 - decay)


def _build_root_sampler_tensors(
    ds: TrajectoryDataset, device: torch.device
) -> tuple[Tensor, Tensor, int]:
    """Build padded [num_roots, max_experts_per_root] index table for uniform root sampling."""
    r2r = ds.row_to_root_idx
    n_roots = int(np.max(r2r)) + 1 if r2r.size > 0 else 1
    buckets: list[list[int]] = [[] for _ in range(n_roots)]
    for row_i, root_i in enumerate(r2r.tolist()):
        buckets[root_i].append(row_i)
    non_empty = [b for b in buckets if b]
    max_e = max(len(b) for b in non_empty)
    table = np.zeros((len(non_empty), max_e), dtype=np.int64)
    counts = np.zeros(len(non_empty), dtype=np.int64)
    for idx, b in enumerate(non_empty):
        table[idx, : len(b)] = b
        counts[idx] = len(b)
    return (
        torch.from_numpy(table).to(device),
        torch.from_numpy(counts).to(device),
        len(non_empty),
    )


def _sample_batch_indices(
    batch_size: int,
    n_rows: int,
    root_table: Tensor | None,
    root_counts: Tensor | None,
    n_roots: int,
    device: torch.device,
    gen: torch.Generator | None = None,
) -> Tensor:
    if root_table is not None and root_counts is not None:
        r_idx = torch.randint(0, n_roots, (batch_size,), device=device, generator=gen)
        cnts = root_counts[r_idx]
        # Uniform index in [0, cnts[i]) via floor(u * cnts)
        u = torch.rand((batch_size,), device=device, generator=gen)
        e_off = torch.floor(u * cnts.to(torch.float32)).to(torch.long).clamp(min=0)
        e_off = torch.minimum(e_off, cnts - 1)
        return root_table[r_idx, e_off]
    return torch.randint(0, n_rows, (batch_size,), device=device, generator=gen)


def _save_atomic_checkpoint(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_energy_transformer(
    model: EnergyTransformer,
    train_data: TrajectoryDataset,
    val_data: TrajectoryDataset | None = None,
    *,
    cfg: TrainEnergyConfig | None = None,
    device: torch.device | None = None,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
) -> TrainEnergyResult:
    """Train EnergyTransformer in strict FP32 via Equilibrium Matching + Contrastive Margin.

    Supports CUDA Graph capture (single-batch & microbatch gradient accumulation), fused AdamW,
    foreach EMA, root-uniform sampling, validation-only selection, and atomic resumable checkpoints.
    """
    cfg = cfg or TrainEnergyConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = dev.type == "cuda"

    model = model.to(dev).float()
    ema_model = copy.deepcopy(model).to(dev).float()
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    obs_tr = torch.from_numpy(train_data.canonical_obstacles).to(dev)
    mask_tr = torch.from_numpy(train_data.obstacle_masks).to(dev)
    clean_tr = torch.from_numpy(train_data.clean_z).to(dev)
    neg_tr = torch.from_numpy(train_data.negative_z).to(dev)
    nvm_tr = torch.from_numpy(train_data.neg_valid_mask).to(dev)
    n_tr = int(obs_tr.shape[0])

    root_table: Tensor | None = None
    root_counts: Tensor | None = None
    n_roots = n_tr
    if cfg.root_uniform_sampling:
        root_table, root_counts, n_roots = _build_root_sampler_tensors(train_data, dev)

    val_tensors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
    if val_data is not None and val_data.clean_z.shape[0] > 0:
        v_obs = torch.from_numpy(val_data.canonical_obstacles).to(dev)
        v_mask = torch.from_numpy(val_data.obstacle_masks).to(dev)
        v_clean = torch.from_numpy(val_data.clean_z).to(dev)
        v_neg = torch.from_numpy(val_data.negative_z).to(dev)
        v_nvm = torch.from_numpy(val_data.neg_valid_mask).to(dev)
        v_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 77777)
        v_eps = torch.randn(v_clean.shape, device=dev, dtype=torch.float32, generator=v_gen)
        v_gam = torch.rand((v_clean.shape[0], 1, 1), device=dev, dtype=torch.float32, generator=v_gen)
        val_tensors = (v_obs, v_mask, v_clean, v_neg, v_nvm, v_eps, v_gam)

    eff_bs = min(cfg.batch_size, max(1, n_tr))
    micro_bs = min(cfg.microbatch_size or eff_bs, eff_bs)
    accum_steps = max(1, eff_bs // micro_bs)
    micro_bs = eff_bs // accum_steps

    lr_tensor = torch.tensor(cfg.lr, device=dev, dtype=torch.float32)
    can_use_graphs = is_cuda and cfg.use_cuda_graphs
    opt_kwargs: dict[str, Any] = {"lr": lr_tensor if can_use_graphs else cfg.lr, "betas": (0.9, 0.95), "weight_decay": cfg.weight_decay}
    if is_cuda:
        opt_kwargs["fused"] = True
        if can_use_graphs:
            opt_kwargs["capturable"] = True
    opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    start_step = 0
    train_losses: list[float] = []
    val_losses: list[tuple[int, float]] = []
    best_val: float | None = None
    best_step = 0
    best_ema_state: dict[str, Tensor] | None = None
    ckpt_sha: str | None = None

    latest_ckpt = checkpoint_dir / "latest.pt" if checkpoint_dir is not None else None
    best_ckpt = checkpoint_dir / "best_ema.pt" if checkpoint_dir is not None else None
    if resume and latest_ckpt is not None and latest_ckpt.exists():
        state = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        ema_model.load_state_dict(state["ema_model"])
        opt.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        train_losses = list(state.get("train_losses", []))
        val_losses = [tuple(x) for x in state.get("val_losses", [])]
        best_val = state.get("best_val_loss")
        best_step = int(state.get("best_step", 0))
        if best_ckpt is not None and best_ckpt.exists():
            best_ema_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)["ema_model"]

    torch.manual_seed(cfg.seed + start_step)
    if is_cuda:
        torch.cuda.manual_seed_all(cfg.seed + start_step)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed + start_step)

    warmup_steps = max(1, int(cfg.steps * cfg.warmup_fraction))
    model_params = list(model.parameters())
    ema_params = list(ema_model.parameters())

    def eval_val(m: EnergyTransformer) -> float:
        if val_tensors is None:
            return float("nan")
        m.eval()
        v_obs, v_mask, v_clean, v_neg, v_nvm, v_eps, v_gam = val_tensors
        bs = min(micro_bs, int(v_obs.shape[0]))
        tot = torch.zeros((), device=dev, dtype=torch.float32)
        cnt = 0
        for s_i in range(0, int(v_obs.shape[0]), bs):
            e_i = min(int(v_obs.shape[0]), s_i + bs)
            out = compute_eqm_ems_loss(
                m,
                v_obs[s_i:e_i],
                v_mask[s_i:e_i],
                v_clean[s_i:e_i],
                v_neg[s_i:e_i],
                neg_valid_mask=v_nvm[s_i:e_i],
                cfg=cfg.loss_cfg,
                eps=v_eps[s_i:e_i],
                gamma=v_gam[s_i:e_i],
                create_graph=False,
            )
            tot = tot + out.total.detach() * float(e_i - s_i)
            cnt += e_i - s_i
        return float((tot / float(max(1, cnt))).item())

    # ---- Optional CUDA Graph capture (saves ~30-36x eager dispatch overhead!) ----
    used_graphs = False
    micro_graph: torch.cuda.CUDAGraph | None = None
    update_graph: torch.cuda.CUDAGraph | None = None
    loss_acc_buf: Tensor | None = None

    if can_use_graphs and start_step < cfg.steps:
        # Save exact pre-warmup weights & optimizer state so calibration doesn't shift training!
        saved_model = copy.deepcopy(model.state_dict())
        saved_ema = copy.deepcopy(ema_model.state_dict())
        saved_opt = copy.deepcopy(opt.state_dict())
        # Snapshot exact pre-warmup AdamW moment & step tensors so CUDA Graph resume preserves history!
        saved_opt_tensors: dict[Tensor, dict[str, Tensor]] = {
            p: {k_st: v_st.detach().clone() for k_st, v_st in st.items() if isinstance(v_st, Tensor)}
            for p, st in opt.state.items()
        }
        try:
            model.train()
            loss_acc_buf = torch.zeros((), device=dev, dtype=torch.float32)
            # Ensure optimizer param groups share the live lr_tensor address even after checkpoint load
            for pg in opt.param_groups:
                pg["lr"] = lr_tensor
            # Allocate persistent .grad buffers before capture
            opt.zero_grad(set_to_none=False)
            for p in model_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)

            def _micro_body() -> None:
                idx = _sample_batch_indices(micro_bs, n_tr, root_table, root_counts, n_roots, dev)
                out = compute_eqm_ems_loss(
                    model,
                    obs_tr[idx],
                    mask_tr[idx],
                    clean_tr[idx],
                    neg_tr[idx],
                    neg_valid_mask=nvm_tr[idx],
                    cfg=cfg.loss_cfg,
                    create_graph=True,
                )
                scaled = out.total * (1.0 / float(accum_steps))
                scaled.backward()
                assert loss_acc_buf is not None
                loss_acc_buf.add_(scaled.detach())

            def _update_body() -> None:
                torch.nn.utils.clip_grad_norm_(model_params, cfg.grad_clip_norm, foreach=True)
                opt.step()
                opt.zero_grad(set_to_none=False)

            def _reset_state_in_place() -> None:
                with torch.no_grad():
                    for k_name, p_ref in saved_model.items():
                        model.state_dict()[k_name].copy_(p_ref)
                    for k_name, p_ref in saved_ema.items():
                        ema_model.state_dict()[k_name].copy_(p_ref)
                    for p in model_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        else:
                            p.grad.zero_()
                    # Restore pre-warmup AdamW buffers IN PLACE (preserving resumed moments & CUDA Graph addresses!)
                    for p in model_params:
                        st = opt.state.get(p)
                        if not st:
                            continue
                        saved_p = saved_opt_tensors.get(p)
                        for buf_key in ("step", "exp_avg", "exp_avg_sq"):
                            if buf_key in st and isinstance(st[buf_key], Tensor):
                                if saved_p is not None and buf_key in saved_p:
                                    st[buf_key].copy_(saved_p[buf_key].to(device=st[buf_key].device, dtype=st[buf_key].dtype))
                                else:
                                    st[buf_key].zero_()
                assert loss_acc_buf is not None
                loss_acc_buf.zero_()

            # Warmup on side stream (required by PyTorch CUDA Graph capture)
            s_warm = torch.cuda.Stream(device=dev)
            s_warm.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(s_warm):
                for _ in range(3):
                    loss_acc_buf.zero_()
                    _micro_body()
                    _update_body()
            torch.cuda.current_stream(device=dev).wait_stream(s_warm)
            torch.cuda.synchronize(dev)

            _reset_state_in_place()

            micro_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(micro_graph):
                _micro_body()

            update_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(update_graph):
                _update_body()

            _reset_state_in_place()
            used_graphs = True
        except Exception as _cg_exc:
            model.load_state_dict(saved_model)
            ema_model.load_state_dict(saved_ema)
            opt.load_state_dict(saved_opt)
            micro_graph = None
            update_graph = None
            used_graphs = False

    # Re-seed cleanly after graph calibration
    torch.manual_seed(cfg.seed + start_step)
    if is_cuda:
        torch.cuda.manual_seed_all(cfg.seed + start_step)

    t0 = time.perf_counter()
    steps_run = 0
    log_interval = max(1, min(cfg.val_interval, 25))
    loss_ring_dev = torch.zeros((), device=dev, dtype=torch.float32)
    loss_ring_cnt = 0

    for step in range(start_step + 1, cfg.steps + 1):
        lr_val = cfg.lr * _compute_lr_mult(step, cfg.steps, warmup_steps, cfg.min_lr_ratio)
        eff_ema = _compute_ema_decay(step, cfg.ema_decay)
        if used_graphs:
            assert micro_graph is not None and update_graph is not None and loss_acc_buf is not None
            lr_tensor.fill_(lr_val)
            loss_acc_buf.zero_()
            for _ in range(accum_steps):
                micro_graph.replay()
            update_graph.replay()
            _foreach_ema_update(ema_params, model_params, eff_ema)
            loss_ring_dev.add_(loss_acc_buf)
            loss_ring_cnt += 1
        else:
            for pg in opt.param_groups:
                if isinstance(pg["lr"], Tensor):
                    pg["lr"].fill_(lr_val)
                else:
                    pg["lr"] = lr_val
            model.train()
            opt.zero_grad(set_to_none=True)
            step_loss_dev = torch.zeros((), device=dev, dtype=torch.float32)
            for _ in range(accum_steps):
                idx = _sample_batch_indices(micro_bs, n_tr, root_table, root_counts, n_roots, dev, gen)
                out = compute_eqm_ems_loss(
                    model,
                    obs_tr[idx],
                    mask_tr[idx],
                    clean_tr[idx],
                    neg_tr[idx],
                    neg_valid_mask=nvm_tr[idx],
                    cfg=cfg.loss_cfg,
                    create_graph=True,
                )
                scaled = out.total * (1.0 / float(accum_steps))
                scaled.backward()
                step_loss_dev.add_(scaled.detach())
            torch.nn.utils.clip_grad_norm_(model_params, cfg.grad_clip_norm, foreach=True)
            opt.step()
            _foreach_ema_update(ema_params, model_params, eff_ema)
            loss_ring_dev.add_(step_loss_dev)
            loss_ring_cnt += 1

        steps_run += 1
        if step % log_interval == 0 or step == cfg.steps:
            avg_loss = float((loss_ring_dev / float(max(1, loss_ring_cnt))).item())
            if not math.isfinite(avg_loss):
                raise RuntimeError(f"Non-finite training loss {avg_loss} at step {step}")
            train_losses.append(avg_loss)
            loss_ring_dev.zero_()
            loss_ring_cnt = 0

        if val_tensors is not None and (step % cfg.val_interval == 0 or step == cfg.steps):
            v_loss = eval_val(ema_model)
            val_losses.append((step, v_loss))
            if best_val is None or v_loss < best_val:
                best_val = v_loss
                best_step = step
                best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                if best_ckpt is not None:
                    ckpt_sha = _save_atomic_checkpoint(
                        best_ckpt,
                        {
                            "step": step,
                            "val_loss": v_loss,
                            "ema_model": best_ema_state,
                            "config": asdict(cfg),
                        },
                    )

        if latest_ckpt is not None and (step % cfg.checkpoint_interval == 0 or step == cfg.steps):
            ckpt_sha = _save_atomic_checkpoint(
                latest_ckpt,
                {
                    "step": step,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "best_val_loss": best_val,
                    "best_step": best_step,
                    "config": asdict(cfg),
                },
            )
            if checkpoint_dir is not None:
                (checkpoint_dir / "train_meta.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "best_step": best_step,
                            "best_val_loss": best_val,
                            "final_val_loss": val_losses[-1][1] if val_losses else None,
                            "used_cuda_graphs": used_graphs,
                            "checkpoint_sha256": ckpt_sha,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    if is_cuda:
        torch.cuda.synchronize(dev)
    elapsed = max(1e-6, time.perf_counter() - t0)

    if cfg.select_best_on_val and best_ema_state is not None:
        ema_model.load_state_dict({k: v.to(dev) for k, v in best_ema_state.items()})

    final_val = val_losses[-1][1] if val_losses else None
    return TrainEnergyResult(
        model=model,
        ema_model=ema_model,
        train_losses=train_losses,
        val_losses=val_losses,
        final_val_loss=final_val,
        best_val_loss=best_val,
        best_step=best_step,
        steps_per_sec=steps_run / elapsed,
        used_cuda_graphs=used_graphs,
        checkpoint_sha256=ckpt_sha,
    )
