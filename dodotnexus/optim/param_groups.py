from __future__ import annotations

import re
from typing import Any


def is_no_decay_param(name: str, param) -> bool:
    lowered = name.lower()
    return param.ndim <= 1 or lowered.endswith("bias") or "norm" in lowered or "embedding" in lowered


def apply_freeze_regex(model, patterns: list[str]) -> None:
    compiled = [re.compile(pattern) for pattern in patterns or []]
    if not compiled:
        return
    for name, param in model.named_parameters():
        if any(pattern.search(name) for pattern in compiled):
            param.requires_grad = False


def make_param_groups(model, optim_cfg: Any) -> list[dict]:
    apply_freeze_regex(model, list(getattr(optim_cfg, "freeze_regex", []) or []))
    weight_decay = float(getattr(optim_cfg, "weight_decay", 0.0))
    use_no_decay = bool(getattr(optim_cfg, "no_decay", True))
    lr = getattr(optim_cfg, "lr", None)
    lr_mult = dict(getattr(optim_cfg, "lr_mult", {}) or {})
    groups: dict[tuple[float, float], dict] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        decay = 0.0 if use_no_decay and is_no_decay_param(name, param) else weight_decay
        mult = _match_lr_mult(name, lr_mult)
        group_lr = None if lr is None else float(lr) * mult
        key = (decay, -1.0 if group_lr is None else group_lr)
        group = groups.setdefault(key, {"params": [], "weight_decay": decay})
        if group_lr is not None:
            group["lr"] = group_lr
        group["params"].append(param)
    return list(groups.values())


def _match_lr_mult(name: str, lr_mult: dict[str, float]) -> float:
    for pattern, mult in lr_mult.items():
        if re.search(pattern, name):
            return float(mult)
    return 1.0

