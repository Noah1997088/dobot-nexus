from __future__ import annotations

from typing import Any

import torch


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def update(self, value, n: int = 1) -> None:
        value = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
        self.total += value * n
        self.count += n

    def compute(self) -> float:
        return self.total / max(self.count, 1)

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0


def masked_mean(x: torch.Tensor, mask: torch.Tensor | None = None, eps: float = 1e-8) -> torch.Tensor:
    if mask is None:
        return x.mean()
    mask = mask.to(device=x.device, dtype=x.dtype)
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    return (x * mask).sum() / mask.sum().clamp_min(eps)


def action_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    return masked_mean((pred - target).abs(), mask)


def action_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    return masked_mean((pred - target).square(), mask)


def to_float_dict(metrics: dict[str, Any]) -> dict[str, float]:
    out = {}
    for key, value in metrics.items():
        if torch.is_tensor(value):
            value = value.detach().float().mean().cpu().item()
        out[key] = float(value)
    return out


def prefix_metrics(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}/{key}": value for key, value in metrics.items()}

