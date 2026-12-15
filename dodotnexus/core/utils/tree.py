from __future__ import annotations

from collections.abc import Mapping

import torch


def tree_map(fn, tree):
    if isinstance(tree, Mapping):
        return type(tree)((key, tree_map(fn, value)) for key, value in tree.items())
    if isinstance(tree, list):
        return [tree_map(fn, value) for value in tree]
    if isinstance(tree, tuple):
        return tuple(tree_map(fn, value) for value in tree)
    return fn(tree)


def tree_to_device(tree, device):
    return tree_map(lambda x: x.to(device) if torch.is_tensor(x) else x, tree)


def tree_detach(tree):
    return tree_map(lambda x: x.detach() if torch.is_tensor(x) else x, tree)


def tree_to_float(tree):
    def convert(x):
        if torch.is_tensor(x):
            return x.detach().float().mean().cpu().item()
        return x

    return tree_map(convert, tree)


def flatten_dict(d: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in d.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten_dict(value, full_key))
        else:
            out[full_key] = value
    return out

