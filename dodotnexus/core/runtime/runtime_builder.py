from __future__ import annotations

from core.base.train_runtime import BaseTrainRuntime
from core.runtime.accelerate_runtime import AccelerateRuntime


def build_runtime(cfg, run_dir) -> BaseTrainRuntime:
    launcher = getattr(cfg.runtime, "launcher", "accelerate")
    if launcher == "accelerate":
        return AccelerateRuntime(cfg, run_dir=run_dir)
    raise ValueError(f"Unsupported runtime launcher: {launcher}")

