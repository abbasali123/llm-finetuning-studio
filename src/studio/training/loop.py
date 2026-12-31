"""One training loop for every task: warmup + linear decay, gradient accumulation and clipping,
mixed precision on CUDA, per-step tracking and cooperative cancellation."""

from __future__ import annotations

import contextlib
import math
import random
from collections.abc import Callable
from typing import Any

import torch

from studio.training.config import TrainConfig
from studio.training.tracker import Tracker

LossFn = Callable[[Any, dict], tuple[torch.Tensor, dict[str, float]]]


def batches(rows: list, batch_size: int, collate: Callable[[list], dict], seed: int, epoch: int):
    order = list(range(len(rows)))
    random.Random(seed + epoch).shuffle(order)
    for i in range(0, len(order), batch_size):
        yield collate([rows[j] for j in order[i : i + batch_size]])


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}


def train(
    model: Any,
    rows: list,
    collate: Callable[[list], dict],
    loss_fn: LossFn,
    cfg: TrainConfig,
    tracker: Tracker,
    device: torch.device,
) -> dict:
    """Returns {"steps": n, "stopped": bool, "final_loss": x}."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    micro_per_epoch = math.ceil(len(rows) / cfg.batch_size)
    steps_per_epoch = max(1, math.ceil(micro_per_epoch / cfg.grad_accum))
    total = min(cfg.max_steps or 10**9, cfg.epochs * steps_per_epoch)
    warm = max(1, int(cfg.warmup_ratio * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))
    )
    tracker.set(total_steps=total)
    use_amp = device.type == "cuda"
    step, stopped, last = 0, False, float("nan")
    model.train()
    for epoch in range(cfg.epochs):
        accum: dict[str, float] = {}
        micro = 0
        for batch in batches(rows, cfg.batch_size, collate, cfg.seed, epoch):
            amp = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp:
                loss, extra = loss_fn(model, to_device(batch, device))
            (loss / cfg.grad_accum).backward()
            for k, v in {"loss": float(loss), **extra}.items():
                accum[k] = accum.get(k, 0.0) + v / cfg.grad_accum
            micro += 1
            if micro % cfg.grad_accum and micro != micro_per_epoch:
                continue
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            last = accum.get("loss", last)
            tracker.log(
                step,
                lr=sched.get_last_lr()[0],
                grad_norm=gnorm,
                **{f"train_{k}": v for k, v in accum.items()},
            )
            accum = {}
            if tracker.should_stop():
                stopped = True
                break
            if step >= total:
                break
        if stopped or step >= total:
            break
    model.eval()
    return {"steps": step, "stopped": stopped, "final_loss": last}
