from __future__ import annotations

from typing import Any


class BaseTrainRuntime:
    """Execution-environment interface for distributed, precision, and checkpoint work."""

    def prepare(self, *objects):
        raise NotImplementedError

    def accumulate(self, model):
        raise NotImplementedError

    def backward(self, loss):
        raise NotImplementedError

    def clip_grad_norm_(self, parameters, max_norm: float):
        raise NotImplementedError

    def unwrap_model(self, model):
        raise NotImplementedError

    def resolve_checkpoint_path(self, path):
        raise NotImplementedError

    def save_training_state(self, ckpt_dir, *, extra_state=None) -> None:
        raise NotImplementedError

    def load_training_state(self, ckpt_dir) -> dict[str, Any]:
        raise NotImplementedError

    def save_checkpoint(self, model, ckpt_dir, *, extra_state=None) -> None:
        raise NotImplementedError

    def load_checkpoint(self, model, ckpt_dir) -> dict[str, Any]:
        raise NotImplementedError

    def gather_for_metrics(self, x):
        raise NotImplementedError

    def reduce(self, x, reduction: str = "mean"):
        raise NotImplementedError

    def wait_for_everyone(self) -> None:
        raise NotImplementedError

    @property
    def device(self):
        raise NotImplementedError

    @property
    def is_main_process(self) -> bool:
        raise NotImplementedError

    @property
    def sync_gradients(self) -> bool:
        raise NotImplementedError

