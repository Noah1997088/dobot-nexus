from __future__ import annotations

import torch

from optim.param_groups import make_param_groups


def build_optimizer(optim_cfg, model):
    groups = model.get_param_groups(optim_cfg) if hasattr(model, "get_param_groups") else None
    if groups is None:
        groups = make_param_groups(model, optim_cfg)
    name = getattr(optim_cfg, "name", "adamw").lower()
    lr = float(getattr(optim_cfg, "lr", 1e-4))
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=tuple(getattr(optim_cfg, "betas", (0.9, 0.95))))
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, betas=tuple(getattr(optim_cfg, "betas", (0.9, 0.999))))
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=float(getattr(optim_cfg, "momentum", 0.0)))
    raise ValueError(f"Unsupported optimizer: {name}")

