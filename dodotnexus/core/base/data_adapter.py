from __future__ import annotations

from typing import Any


class BaseDataAdapter:
    """Model-owned adapter for data entering and leaving a policy."""

    def encode_train_batch(self, raw_batch: dict[str, Any], device=None) -> dict[str, Any]:
        raise NotImplementedError

    def encode_obs(self, obs: dict[str, Any], device=None) -> dict[str, Any]:
        raise NotImplementedError

    def decode_action(self, model_action):
        raise NotImplementedError

    def decode_gt_action(self, raw_batch_or_encoded_batch):
        raise NotImplementedError

    def fit(self, dataset) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass

