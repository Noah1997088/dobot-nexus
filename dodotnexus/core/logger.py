from __future__ import annotations

from pathlib import Path
from typing import Any

from core.utils.tree import flatten_dict


class BaseLogger:
    def log(self, metrics: dict, step: int, prefix: str | None = None) -> None:
        raise NotImplementedError

    def log_config(self, cfg: dict) -> None:
        pass

    def log_artifact(self, path: str | Path, name: str | None = None) -> None:
        pass

    def close(self) -> None:
        pass


class NullLogger(BaseLogger):
    def log(self, *args, **kwargs) -> None:
        pass

    def log_config(self, *args, **kwargs) -> None:
        pass

    def log_artifact(self, *args, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


class ConsoleLogger(BaseLogger):
    def log(self, metrics: dict, step: int, prefix: str | None = None) -> None:
        payload = _prefix_metrics(metrics, prefix)
        values = " ".join(f"{key}={value}" for key, value in payload.items())
        print(f"step={step} {values}")


class FileLogger(BaseLogger):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def log(self, metrics: dict, step: int, prefix: str | None = None) -> None:
        payload = _prefix_metrics(metrics, prefix)
        values = " ".join(f"{key}={value}" for key, value in payload.items())
        self._handle.write(f"step={step} {values}\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class WandbLogger(BaseLogger):
    def __init__(self, cfg, run_dir: str | Path, mode: str = "train"):
        import wandb

        self._wandb = wandb
        self.run = wandb.init(
            project=getattr(cfg.wandb, "project", None),
            entity=getattr(cfg.wandb, "entity", None),
            name=f"{cfg.exp.name}_{mode}",
            dir=str(run_dir),
            mode=getattr(cfg.wandb, "mode", None),
            config=_plain(cfg),
        )

    def log(self, metrics: dict, step: int, prefix: str | None = None) -> None:
        self.run.log(_prefix_metrics(metrics, prefix), step=step)

    def log_config(self, cfg: dict) -> None:
        self.run.config.update(cfg, allow_val_change=True)

    def log_artifact(self, path: str | Path, name: str | None = None) -> None:
        artifact = self._wandb.Artifact(name or Path(path).stem, type="file")
        artifact.add_file(str(path))
        self.run.log_artifact(artifact)

    def close(self) -> None:
        self.run.finish()


class TensorBoardLogger(BaseLogger):
    def __init__(self, cfg, run_dir: str | Path, mode: str = "train"):
        from torch.utils.tensorboard import SummaryWriter

        tb_cfg = getattr(cfg, "tensorboard", {})
        log_dir = getattr(tb_cfg, "log_dir", None)
        flush_secs = int(getattr(tb_cfg, "flush_secs", 30))
        self.log_dir = Path(log_dir) if log_dir else Path(run_dir) / "tensorboard" / mode
        self.log_dir = self.log_dir.resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=flush_secs)

    def log(self, metrics: dict, step: int, prefix: str | None = None) -> None:
        for key, value in _prefix_metrics(metrics, prefix).items():
            scalar = _to_scalar(value)
            if scalar is not None:
                self.writer.add_scalar(key, scalar, step)

    def log_config(self, cfg: dict) -> None:
        self.writer.add_text("config", f"```yaml\n{cfg}\n```", 0)

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()


class CompositeLogger(BaseLogger):
    def __init__(self, loggers: list[BaseLogger]):
        self.loggers = loggers

    def log(self, metrics: dict, step: int, prefix: str | None = None) -> None:
        for logger in self.loggers:
            logger.log(metrics, step, prefix)

    def log_config(self, cfg: dict) -> None:
        for logger in self.loggers:
            logger.log_config(cfg)

    def log_artifact(self, path: str | Path, name: str | None = None) -> None:
        for logger in self.loggers:
            logger.log_artifact(path, name)

    def close(self) -> None:
        for logger in self.loggers:
            logger.close()


def build_logger(cfg, run_dir, *, is_main_process: bool, mode: str = "train") -> BaseLogger:
    if not is_main_process:
        return NullLogger()
    loggers: list[BaseLogger] = []
    if getattr(getattr(cfg, "logging", {}), "console", True):
        loggers.append(ConsoleLogger())
    if getattr(getattr(cfg, "logging", {}), "file", True):
        loggers.append(FileLogger(Path(run_dir) / "log" / f"{mode}.log"))
    if getattr(getattr(cfg, "tensorboard", {}), "enabled", False):
        loggers.append(TensorBoardLogger(cfg, run_dir, mode=mode))
    if getattr(getattr(cfg, "wandb", {}), "enabled", False):
        loggers.append(WandbLogger(cfg, run_dir, mode=mode))
    return CompositeLogger(loggers) if loggers else NullLogger()


def _prefix_metrics(metrics: dict[str, Any], prefix: str | None) -> dict[str, Any]:
    flat = flatten_dict(metrics)
    if prefix:
        return {f"{prefix}/{key}": value for key, value in flat.items()}
    return flat


def _plain(cfg):
    if isinstance(cfg, dict):
        return {key: _plain(value) for key, value in cfg.items()}
    if isinstance(cfg, list):
        return [_plain(value) for value in cfg]
    return cfg


def _to_scalar(value: Any) -> float | None:
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except (TypeError, ValueError):
        return None
