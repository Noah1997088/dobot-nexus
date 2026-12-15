from __future__ import annotations

import re

import torch


def count_parameters(model, trainable_only: bool = True) -> int:
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def get_grad_norm(parameters) -> torch.Tensor:
    grads = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    return torch.norm(torch.stack(grads), 2)


def freeze_by_regex(model, patterns: list[str]) -> None:
    compiled = [re.compile(pattern) for pattern in patterns]
    for name, param in model.named_parameters():
        if any(pattern.search(name) for pattern in compiled):
            param.requires_grad = False


def unfreeze_by_regex(model, patterns: list[str]) -> None:
    compiled = [re.compile(pattern) for pattern in patterns]
    for name, param in model.named_parameters():
        if any(pattern.search(name) for pattern in compiled):
            param.requires_grad = True


def safe_item(x):
    if torch.is_tensor(x):
        return x.detach().cpu().item()
    return x

