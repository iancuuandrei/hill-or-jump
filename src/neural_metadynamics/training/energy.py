"""Equilibrium Matching (EqM) + EMS Contrastive Energy Transformer training loop."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from neural_metadynamics.data.generate import TrajectoryDataset
from neural_metadynamics.losses.eqm_loss import EqMLossConfig, compute_eqm_ems_loss
from neural_metadynamics.model.energy_transformer import EnergyTransformer


@dataclass(frozen=True, slots=True)
class TrainEnergyConfig:
    steps: int = 500
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.995
    warmup_fraction: float = 0.05
    min_lr_ratio: float = 0.1
    val_interval: int = 100
    seed: int = 13
    loss_cfg: EqMLossConfig = EqMLossConfig()


@dataclass(frozen=True, slots=True)
class TrainEnergyResult:
    model: EnergyTransformer
    ema_model: EnergyTransformer
    train_losses: list[float]
    val_losses: list[tuple[int, float]]
    final_val_loss: float


def _update_ema(ema_model: EnergyTransformer, model: EnergyTransformer, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def train_energy_transformer(
    model: EnergyTransformer,
    train_data: TrajectoryDataset,
    val_data: TrajectoryDataset | None = None,
    *,
    cfg: TrainEnergyConfig | None = None,
    device: torch.device | None = None,
) -> TrainEnergyResult:
    """Train EnergyTransformer in strict FP32 via Equilibrium Matching + Contrastive Margin."""
    cfg = cfg or TrainEnergyConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model = model.to(dev).float()
    ema_model = copy.deepcopy(model).to(dev).float()
    ema_model.eval()

    obs_tr = torch.from_numpy(train_data.canonical_obstacles).to(dev)
    mask_tr = torch.from_numpy(train_data.obstacle_masks).to(dev)
    clean_tr = torch.from_numpy(train_data.clean_z).to(dev)
    neg_tr = torch.from_numpy(train_data.negative_z).to(dev)
    n_tr = obs_tr.shape[0]

    val_tensors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
    if val_data is not None:
        v_obs = torch.from_numpy(val_data.canonical_obstacles).to(dev)
        v_mask = torch.from_numpy(val_data.obstacle_masks).to(dev)
        v_clean = torch.from_numpy(val_data.clean_z).to(dev)
        v_neg = torch.from_numpy(val_data.negative_z).to(dev)
        v_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 77777)
        v_eps = torch.randn(v_clean.shape, device=dev, dtype=torch.float32, generator=v_gen)
        v_gam = torch.rand((v_clean.shape[0], 1, 1), device=dev, dtype=torch.float32, generator=v_gen)
        val_tensors = (v_obs, v_mask, v_clean, v_neg, v_eps, v_gam)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay
    )
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    warmup_steps = max(1, int(cfg.steps * cfg.warmup_fraction))

    train_losses: list[float] = []
    val_losses: list[tuple[int, float]] = []

    def eval_val(m: EnergyTransformer) -> float:
        if val_tensors is None:
            return float("nan")
        m.eval()
        v_obs, v_mask, v_clean, v_neg, v_eps, v_gam = val_tensors
        bs = min(cfg.batch_size, v_obs.shape[0])
        tot = 0.0
        cnt = 0
        for start in range(0, v_obs.shape[0], bs):
            end = min(v_obs.shape[0], start + bs)
            out = compute_eqm_ems_loss(
                m, v_obs[start:end], v_mask[start:end], v_clean[start:end], v_neg[start:end],
                cfg=cfg.loss_cfg, eps=v_eps[start:end], gamma=v_gam[start:end],
            )
            tot += float(out.total.detach().item()) * (end - start)
            cnt += end - start
        return tot / float(max(1, cnt))

    for step in range(1, cfg.steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= warmup_steps:
            lr_mult = float(step) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, cfg.steps - warmup_steps))
            lr_mult = cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cfg.lr * lr_mult

        model.train()
        idx = torch.randint(0, n_tr, (min(cfg.batch_size, n_tr),), device=dev, generator=gen)
        opt.zero_grad(set_to_none=True)
        out = compute_eqm_ems_loss(
            model, obs_tr[idx], mask_tr[idx], clean_tr[idx], neg_tr[idx], cfg=cfg.loss_cfg
        )
        out.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        opt.step()
        _update_ema(ema_model, model, cfg.ema_decay)

        train_losses.append(float(out.total.detach().item()))
        if val_tensors is not None and (step % cfg.val_interval == 0 or step == cfg.steps):
            val_losses.append((step, eval_val(ema_model)))

    final_val = val_losses[-1][1] if val_losses else (train_losses[-1] if train_losses else float("nan"))
    return TrainEnergyResult(
        model=model,
        ema_model=ema_model,
        train_losses=train_losses,
        val_losses=val_losses,
        final_val_loss=final_val,
    )
