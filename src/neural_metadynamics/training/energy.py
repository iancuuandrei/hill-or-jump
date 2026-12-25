"""High-throughput CUDA-Graph EqM + EMS Energy Transformer trainer with exact bit-faithful resume."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import signal
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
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
    config_sha256: str | None = None
    dataset_sha256: str | None = None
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
    train_curve: list[tuple[int, float]] = field(default_factory=list)
    val_metrics: list[dict[str, float]] = field(default_factory=list)
    best_val_metrics: dict[str, float] | None = None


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


def _dataset_fingerprint(ds: TrajectoryDataset) -> str:
    h = hashlib.sha256()
    h.update(str(ds.clean_z.shape).encode("utf-8"))
    h.update(ds.clean_z[: min(8, len(ds.clean_z))].tobytes())
    h.update(ds.canonical_obstacles[: min(8, len(ds.canonical_obstacles))].tobytes())
    return h.hexdigest()[:16]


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


def _capture_rng_state(dev: torch.device, gen: torch.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {
        "cpu": torch.get_rng_state().detach().cpu(),
        "gen": gen.get_state().detach().cpu(),
    }
    if dev.type == "cuda":
        out["cuda"] = torch.cuda.get_rng_state(dev).detach().cpu()
    return out


def _restore_rng_state(rng_state: dict[str, Any] | None, dev: torch.device, gen: torch.Generator) -> bool:
    if not rng_state:
        return False
    if "cpu" in rng_state:
        torch.set_rng_state(rng_state["cpu"].to(dtype=torch.uint8, device="cpu"))
    if dev.type == "cuda" and "cuda" in rng_state:
        torch.cuda.set_rng_state(rng_state["cuda"].to(dtype=torch.uint8, device="cpu"), dev)
    if "gen" in rng_state:
        gen.set_state(rng_state["gen"].to(dtype=torch.uint8, device="cpu"))
    return True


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

    Fixes Astra P0 #4/#5 & Opus P1 #12/#13:
    - Atomically embeds `best_ema_model`, `best_val_metrics`, `best_ckpt_sha256`, CPU/CUDA/gen RNG
      states, incomplete loss-window accumulators, throughput, and config/dataset hashes inside `latest.pt`.
    - Restores RNG states AFTER CUDA Graph calibration -> exact 0.0 interrupted-vs-uninterrupted divergence.
    - Installs a graceful SIGINT handler to write an atomic checkpoint on Colab preemption.
    """
    cfg = cfg or TrainEnergyConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = dev.type == "cuda"
    ds_fp = cfg.dataset_sha256 or _dataset_fingerprint(train_data)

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
    opt_kwargs: dict[str, Any] = {
        "lr": lr_tensor if can_use_graphs else cfg.lr,
        "betas": (0.9, 0.95),
        "weight_decay": cfg.weight_decay,
    }
    if is_cuda:
        opt_kwargs["fused"] = True
        if can_use_graphs:
            opt_kwargs["capturable"] = True
    opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    start_step = 0
    train_losses: list[float] = []
    train_curve: list[tuple[int, float]] = []
    val_losses: list[tuple[int, float]] = []
    val_metrics: list[dict[str, float]] = []
    best_val: float | None = None
    best_step = 0
    best_val_metrics: dict[str, float] | None = None
    best_ema_state: dict[str, Tensor] | None = None
    best_ckpt_sha: str | None = None
    latest_ckpt_sha: str | None = None
    saved_rng_state: dict[str, Any] | None = None
    persisted_sps: float = 0.0
    persisted_graphs: bool = False
    loss_ring_init_val: float = 0.0
    loss_ring_cnt: int = 0

    latest_ckpt = checkpoint_dir / "latest.pt" if checkpoint_dir is not None else None
    best_ckpt = checkpoint_dir / "best_ema.pt" if checkpoint_dir is not None else None
    if resume and latest_ckpt is not None and latest_ckpt.exists():
        state = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        saved_cfg_sha = state.get("config_sha256")
        if cfg.config_sha256 and saved_cfg_sha and saved_cfg_sha != cfg.config_sha256:
            raise ValueError(
                f"Checkpoint config_sha256 mismatch ({saved_cfg_sha[:12]} != {cfg.config_sha256[:12]}). "
                "Use --fresh or matching config."
            )
        saved_ds_fp = state.get("dataset_sha256")
        if saved_ds_fp and saved_ds_fp != ds_fp:
            raise ValueError(
                f"Checkpoint dataset fingerprint mismatch ({saved_ds_fp} != {ds_fp}). Use --fresh."
            )
        start_step = int(state["step"])
        if start_step > cfg.steps:
            raise ValueError(f"Checkpoint step {start_step} exceeds configured steps {cfg.steps}.")
        model.load_state_dict(state["model"])
        ema_model.load_state_dict(state["ema_model"])
        opt.load_state_dict(state["optimizer"])
        train_losses = list(state.get("train_losses", []))
        train_curve = [(int(x[0]), float(x[1])) for x in state.get("train_curve", [])]
        val_losses = [(int(x[0]), float(x[1])) for x in state.get("val_losses", [])]
        val_metrics = list(state.get("val_metrics", []))
        best_val = state.get("best_val_loss")
        best_step = int(state.get("best_step", 0))
        best_val_metrics = state.get("best_val_metrics")
        best_ckpt_sha = state.get("best_ckpt_sha256")
        persisted_sps = float(state.get("steps_per_sec", 0.0))
        persisted_graphs = bool(state.get("used_cuda_graphs", False))
        saved_rng_state = state.get("rng_state")
        loss_ring_init_val = float(state.get("loss_ring_val", 0.0))
        loss_ring_cnt = int(state.get("loss_ring_cnt", 0))
        # Prefer atomically embedded best_ema_model (guaranteed consistent with best_step & best_val!)
        if "best_ema_model" in state and state["best_ema_model"] is not None:
            best_ema_state = {k: v.detach().cpu() for k, v in state["best_ema_model"].items()}
        elif best_ckpt is not None and best_ckpt.exists():
            b_obj = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            if int(b_obj.get("step", -1)) == best_step:
                best_ema_state = b_obj["ema_model"]

    torch.manual_seed(cfg.seed)
    if is_cuda:
        torch.cuda.manual_seed_all(cfg.seed)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)

    warmup_steps = max(1, int(cfg.steps * cfg.warmup_fraction))
    model_params = list(model.parameters())
    ema_params = list(ema_model.parameters())

    def eval_val(m: EnergyTransformer, step_num: int) -> dict[str, float]:
        if val_tensors is None:
            return {"step": float(step_num), "total": float("nan")}
        m.eval()
        v_obs, v_mask, v_clean, v_neg, v_nvm, v_eps, v_gam = val_tensors
        bs = min(micro_bs, int(v_obs.shape[0]))
        acc_tot = torch.zeros((), device=dev, dtype=torch.float32)
        acc_eqm = torch.zeros((), device=dev, dtype=torch.float32)
        acc_cl = torch.zeros((), device=dev, dtype=torch.float32)
        acc_mg = torch.zeros((), device=dev, dtype=torch.float32)
        acc_pe = torch.zeros((), device=dev, dtype=torch.float32)
        acc_ne = torch.zeros((), device=dev, dtype=torch.float32)
        acc_rk = torch.zeros((), device=dev, dtype=torch.float32)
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
            w = float(e_i - s_i)
            acc_tot = acc_tot + out.total.detach() * w
            acc_eqm = acc_eqm + out.eqm.detach() * w
            acc_cl = acc_cl + out.contrastive.detach() * w
            acc_mg = acc_mg + out.margin.detach() * w
            acc_pe = acc_pe + out.pos_energy.detach() * w
            acc_ne = acc_ne + out.neg_energy.detach() * w
            acc_rk = acc_rk + out.neg_ranked_higher.detach() * w
            cnt += e_i - s_i
        inv = 1.0 / float(max(1, cnt))
        pos_e = float((acc_pe * inv).item())
        neg_e = float((acc_ne * inv).item())
        return {
            "step": float(step_num),
            "total": float((acc_tot * inv).item()),
            "eqm": float((acc_eqm * inv).item()),
            "contrastive": float((acc_cl * inv).item()),
            "margin": float((acc_mg * inv).item()),
            "pos_energy": pos_e,
            "neg_energy": neg_e,
            "energy_gap": neg_e - pos_e,
            "neg_ranked_higher_rate": float((acc_rk * inv).item()),
        }

    # ---- Optional CUDA Graph capture (saves ~30-37x eager dispatch overhead!) ----
    used_graphs = persisted_graphs
    micro_graph: torch.cuda.CUDAGraph | None = None
    update_graph: torch.cuda.CUDAGraph | None = None
    loss_acc_buf: Tensor | None = None

    if can_use_graphs and start_step < cfg.steps:
        saved_model = copy.deepcopy(model.state_dict())
        saved_ema = copy.deepcopy(ema_model.state_dict())
        saved_opt = copy.deepcopy(opt.state_dict())
        saved_opt_tensors: dict[Tensor, dict[str, Tensor]] = {
            p: {k_st: v_st.detach().clone() for k_st, v_st in st.items() if isinstance(v_st, Tensor)}
            for p, st in opt.state.items()
        }
        try:
            model.train()
            loss_acc_buf = torch.zeros((), device=dev, dtype=torch.float32)
            for pg in opt.param_groups:
                pg["lr"] = lr_tensor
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
        except Exception:
            model.load_state_dict(saved_model)
            ema_model.load_state_dict(saved_ema)
            opt.load_state_dict(saved_opt)
            micro_graph = None
            update_graph = None
            used_graphs = False

    # Restore exact saved RNG state AFTER graph calibration (0.0 bit-identical resume!)
    if not _restore_rng_state(saved_rng_state, dev, gen):
        torch.manual_seed(cfg.seed)
        if is_cuda:
            torch.cuda.manual_seed_all(cfg.seed)
        gen.manual_seed(cfg.seed)

    t0 = time.perf_counter()
    steps_run = 0
    log_interval = max(1, min(cfg.val_interval, 25))
    loss_ring_dev = torch.tensor(loss_ring_init_val, device=dev, dtype=torch.float32)

    interrupt_requested = False

    def _save_latest_bundle(cur_step: int, cur_sps: float) -> str | None:
        if latest_ckpt is None:
            return None
        sha = _save_atomic_checkpoint(
            latest_ckpt,
            {
                "step": cur_step,
                "config_sha256": cfg.config_sha256,
                "dataset_sha256": ds_fp,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "best_ema_model": best_ema_state,
                "optimizer": opt.state_dict(),
                "rng_state": _capture_rng_state(dev, gen),
                "loss_ring_val": float(loss_ring_dev.item()),
                "loss_ring_cnt": loss_ring_cnt,
                "train_losses": train_losses,
                "train_curve": train_curve,
                "val_losses": val_losses,
                "val_metrics": val_metrics,
                "best_val_loss": best_val,
                "best_step": best_step,
                "best_val_metrics": best_val_metrics,
                "best_ckpt_sha256": best_ckpt_sha,
                "steps_per_sec": cur_sps,
                "used_cuda_graphs": used_graphs,
                "config": asdict(cfg),
            },
        )
        if checkpoint_dir is not None:
            (checkpoint_dir / "train_meta.json").write_text(
                json.dumps(
                    {
                        "step": cur_step,
                        "best_step": best_step,
                        "best_val_loss": best_val,
                        "final_val_loss": val_losses[-1][1] if val_losses else None,
                        "best_val_metrics": best_val_metrics,
                        "final_val_metrics": val_metrics[-1] if val_metrics else None,
                        "steps_per_sec": cur_sps,
                        "used_cuda_graphs": used_graphs,
                        "best_ckpt_sha256": best_ckpt_sha,
                        "latest_ckpt_sha256": sha,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return sha

    def _on_sigint(_sig: int, _frame: Any) -> None:
        nonlocal interrupt_requested
        interrupt_requested = True

    prev_sigint = None
    try:
        prev_sigint = signal.signal(signal.SIGINT, _on_sigint)
    except Exception:
        prev_sigint = None

    try:
        for step in range(start_step + 1, cfg.steps + 1):
            lr_val = cfg.lr * _compute_lr_mult(step, cfg.steps, warmup_steps, cfg.min_lr_ratio)
            eff_ema = _compute_ema_decay(step, cfg.ema_decay)
            if used_graphs and micro_graph is not None and update_graph is not None and loss_acc_buf is not None:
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
                train_curve.append((step, avg_loss))
                loss_ring_dev.zero_()
                loss_ring_cnt = 0

            if val_tensors is not None and (step % cfg.val_interval == 0 or step == cfg.steps):
                v_info = eval_val(ema_model, step)
                v_loss = v_info["total"]
                val_losses.append((step, v_loss))
                val_metrics.append(v_info)
                if best_val is None or v_loss < best_val:
                    best_val = v_loss
                    best_step = step
                    best_val_metrics = dict(v_info)
                    best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                    if best_ckpt is not None:
                        best_ckpt_sha = _save_atomic_checkpoint(
                            best_ckpt,
                            {
                                "step": step,
                                "config_sha256": cfg.config_sha256,
                                "dataset_sha256": ds_fp,
                                "val_loss": v_loss,
                                "val_metrics": v_info,
                                "ema_model": best_ema_state,
                                "config": asdict(cfg),
                            },
                        )

            if interrupt_requested:
                cur_sps = steps_run / max(1e-6, time.perf_counter() - t0)
                _save_latest_bundle(step, cur_sps)
                raise KeyboardInterrupt(f"Gracefully checkpointed at step {step} on SIGINT.")

            if latest_ckpt is not None and (step % cfg.checkpoint_interval == 0 or step == cfg.steps):
                cur_sps = steps_run / max(1e-6, time.perf_counter() - t0)
                latest_ckpt_sha = _save_latest_bundle(step, cur_sps)
    finally:
        if prev_sigint is not None:
            with contextlib.suppress(Exception):
                signal.signal(signal.SIGINT, prev_sigint)

    if is_cuda:
        torch.cuda.synchronize(dev)
    elapsed = max(1e-6, time.perf_counter() - t0)
    final_sps = (steps_run / elapsed) if steps_run > 0 else persisted_sps

    if cfg.select_best_on_val and best_ema_state is not None:
        ema_model.load_state_dict({k: v.to(dev) for k, v in best_ema_state.items()})

    # Report evaluated model's SHA (best_ema.pt when selected, else latest.pt)
    evaluated_sha = best_ckpt_sha if (cfg.select_best_on_val and best_ckpt_sha is not None) else latest_ckpt_sha
    final_val = val_losses[-1][1] if val_losses else None
    return TrainEnergyResult(
        model=model,
        ema_model=ema_model,
        train_losses=train_losses,
        val_losses=val_losses,
        final_val_loss=final_val,
        best_val_loss=best_val,
        best_step=best_step,
        steps_per_sec=final_sps,
        used_cuda_graphs=used_graphs,
        checkpoint_sha256=evaluated_sha,
        train_curve=train_curve,
        val_metrics=val_metrics,
        best_val_metrics=best_val_metrics,
    )
