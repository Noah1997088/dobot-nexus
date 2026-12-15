from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from core.base.train_runtime import BaseTrainRuntime


class AccelerateRuntime(BaseTrainRuntime):
    def __init__(self, cfg, run_dir: str | Path):
        precision = getattr(cfg.runtime, "precision", "fp32")
        if precision == "fp32":
            precision = "no"
        self.run_dir = Path(run_dir)
        grad_accum_steps = getattr(getattr(cfg, "train", {}), "grad_accum_steps", 1)
        try:
            from accelerate import Accelerator
            from accelerate import DistributedDataParallelKwargs

            ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

            self.accelerator = Accelerator(
                mixed_precision=precision,
                gradient_accumulation_steps=grad_accum_steps,
                project_dir=str(self.run_dir),
                step_scheduler_with_optimizer=False,
                kwargs_handlers=[ddp_kwargs],
            )
        except Exception:
            self.accelerator = _SingleProcessAccelerator()

    def prepare(self, *objects):
        return self.accelerator.prepare(*objects)

    def accumulate(self, model):
        return self.accelerator.accumulate(model)

    def backward(self, loss):
        return self.accelerator.backward(loss)

    def clip_grad_norm_(self, parameters, max_norm: float):
        return self.accelerator.clip_grad_norm_(parameters, max_norm)

    def unwrap_model(self, model):
        return self.accelerator.unwrap_model(model)

    def resolve_checkpoint_path(self, path):
        path = Path(path)
        if path.is_file() and path.name == "latest.txt":
            target = Path(path.read_text(encoding="utf-8").strip())
            if not target.is_absolute():
                target = path.parent / target
            return target.resolve()
        return path.resolve()

    def save_training_state(self, ckpt_dir, *, extra_state=None) -> None:
        ckpt_dir = Path(ckpt_dir)
        self.wait_for_everyone()
        if self.is_main_process:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.wait_for_everyone()
        self.accelerator.save_state(str(ckpt_dir / "training_state"))
        if extra_state is not None and self.is_main_process:
            self.accelerator.save(extra_state, ckpt_dir / "training_extra.pt")
        self.wait_for_everyone()

    def load_training_state(self, ckpt_dir) -> dict[str, Any]:
        ckpt_dir = self.resolve_checkpoint_path(ckpt_dir)
        self.accelerator.load_state(str(ckpt_dir / "training_state"))
        self.wait_for_everyone()
        extra_path = ckpt_dir / "training_extra.pt"
        if extra_path.exists():
            return torch.load(extra_path, map_location="cpu", weights_only=False)
        return {}

    def save_checkpoint(self, model, ckpt_dir, *, extra_state=None) -> None:
        ckpt_dir = Path(ckpt_dir)
        self.wait_for_everyone()
        if self.is_main_process:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.wait_for_everyone()
        state_dict = self.accelerator.get_state_dict(model)
        if self.is_main_process:
            self.accelerator.save(state_dict, ckpt_dir / "model.pt")
            if extra_state is not None:
                self.accelerator.save(extra_state, ckpt_dir / "extra.pt")
        self.wait_for_everyone()

    def load_checkpoint(self, model, ckpt_dir) -> dict[str, Any]:
        ckpt_dir = self.resolve_checkpoint_path(ckpt_dir)
        state = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
        self.unwrap_model(model).load_state_dict(state, strict=True)
        self.wait_for_everyone()
        extra_path = ckpt_dir / "extra.pt"
        if extra_path.exists():
            return torch.load(extra_path, map_location="cpu", weights_only=False)
        return {}

    def gather_for_metrics(self, x):
        return self.accelerator.gather_for_metrics(x)

    def reduce(self, x, reduction: str = "mean"):
        return self.accelerator.reduce(x, reduction=reduction)

    def wait_for_everyone(self) -> None:
        self.accelerator.wait_for_everyone()

    @property
    def device(self):
        return self.accelerator.device

    @property
    def is_main_process(self) -> bool:
        return self.accelerator.is_main_process

    @property
    def sync_gradients(self) -> bool:
        return self.accelerator.sync_gradients


class _SingleProcessAccelerator:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_main_process = True
        self.sync_gradients = True
        self._objects = ()

    def prepare(self, *objects):
        self._objects = objects
        prepared = tuple(obj.to(self.device) if isinstance(obj, torch.nn.Module) else obj for obj in objects)
        return prepared[0] if len(prepared) == 1 else prepared

    def accumulate(self, model):
        return nullcontext()

    def backward(self, loss):
        loss.backward()

    def clip_grad_norm_(self, parameters, max_norm: float):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def unwrap_model(self, model):
        return model

    def get_state_dict(self, model):
        return self.unwrap_model(model).state_dict()

    def save(self, obj, path):
        torch.save(obj, path)

    def save_state(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for index, obj in enumerate(self._objects):
            if hasattr(obj, "state_dict"):
                torch.save(obj.state_dict(), path / f"object_{index}.pt")

    def load_state(self, path):
        path = Path(path)
        for index, obj in enumerate(self._objects):
            state_path = path / f"object_{index}.pt"
            if state_path.exists() and hasattr(obj, "load_state_dict"):
                obj.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=False))

    def gather_for_metrics(self, x):
        return x

    def reduce(self, x, reduction: str = "mean"):
        return x

    def wait_for_everyone(self):
        pass
