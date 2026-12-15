from __future__ import annotations

from typing import Any

import torch
from torch import nn


class BasePolicy(nn.Module):
    """Thin base class for trainable and inferable policies."""

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def sample_action_chunk(self, batch: dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError

    def get_param_groups(self, optim_cfg: dict[str, Any] | None = None):
        return None

