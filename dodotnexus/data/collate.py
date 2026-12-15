from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch


def flexible_collate(batch: list):
    if not batch:
        return batch
    first = batch[0]
    if torch.is_tensor(first):
        return torch.stack(batch)
    if isinstance(first, np.ndarray):
        return torch.stack([torch.as_tensor(item) for item in batch])
    if isinstance(first, (int, float, bool)):
        return torch.tensor(batch)
    if isinstance(first, str) or first is None:
        return batch
    if isinstance(first, Mapping):
        return {key: flexible_collate([item[key] for item in batch]) for key in first.keys()}
    if isinstance(first, tuple):
        return tuple(flexible_collate([item[i] for item in batch]) for i in range(len(first)))
    if isinstance(first, Sequence):
        return [flexible_collate([item[i] for item in batch]) for i in range(len(first))]
    return batch

