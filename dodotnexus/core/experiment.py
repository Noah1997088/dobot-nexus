from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.config import Config, save_resolved_config, to_plain_dict
from core.logger import BaseLogger, build_logger
from core.runtime.runtime_builder import build_runtime
from core.seed import set_seed


@dataclass
class Experiment:
    cfg: Config
    run_dir: Path
    logger: BaseLogger
    runtime: object
    mode: str = "train"

    @classmethod
    def from_config(cls, cfg, mode: str = "train") -> "Experiment":
        set_seed(int(getattr(cfg.exp, "seed", 0)))
        run_dir = make_run_dir(
            getattr(cfg.exp, "output_dir", "runs"),
            getattr(cfg.exp, "name", "debug"),
            mode=mode,
            auto_suffix=bool(getattr(cfg.exp, "auto_suffix", False)),
        )
        cfg.exp.run_dir = str(run_dir.resolve())
        runtime = build_runtime(cfg, run_dir=run_dir)
        if runtime.is_main_process:
            run_dir.mkdir(parents=True, exist_ok=True)
            save_resolved_config(cfg, run_dir / "config_resolved.yaml")
        runtime.wait_for_everyone()
        logger = build_logger(cfg, run_dir=run_dir, is_main_process=runtime.is_main_process, mode=mode)
        logger.log_config(to_plain_dict(cfg))
        return cls(cfg=cfg, run_dir=run_dir, logger=logger, runtime=runtime, mode=mode)


def make_run_dir(output_dir, name: str, *, mode: str, auto_suffix: bool = False) -> Path:
    suffix = ""
    if mode != "train":
        suffix = f"_{mode}"
    if auto_suffix:
        suffix += "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(output_dir) / f"{name}{suffix}"

