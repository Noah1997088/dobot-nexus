from __future__ import annotations

import math

import torch


def get_warmup_cosine_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return fn


def get_warmup_linear_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(min_lr_ratio, 1.0 - progress)

    return fn


def build_scheduler(scheduler_cfg, optimizer):
    name = getattr(scheduler_cfg, "name", "constant").lower()
    warmup_steps = int(getattr(scheduler_cfg, "warmup_steps", 0))
    total_steps = int(getattr(scheduler_cfg, "total_steps", 1))
    min_lr_ratio = float(getattr(scheduler_cfg, "min_lr_ratio", 0.0))
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    if name == "constant_with_warmup":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup_steps, 1)))
    if name == "warmup_linear":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, get_warmup_linear_lambda(warmup_steps, total_steps, min_lr_ratio))
    if name == "warmup_cosine":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, get_warmup_cosine_lambda(warmup_steps, total_steps, min_lr_ratio))
    raise ValueError(f"Unsupported scheduler: {name}")

