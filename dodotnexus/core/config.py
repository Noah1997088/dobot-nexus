from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dot-access dictionary used for resolved YAML config."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return Config({key: _wrap(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def parse_override(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    if not overrides:
        return cfg
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, raw_value = item.split("=", 1)
        if not key:
            raise ValueError(f"Override has empty key: {item}")
        target = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            current = target.get(part)
            if current is None:
                current = {}
                target[part] = current
            if not isinstance(current, dict):
                raise ValueError(f"Override path {key} crosses non-dict field {part}")
            target = current
        target[parts[-1]] = parse_override(raw_value)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    data = apply_overrides(load_yaml(path), overrides)
    return _wrap(data)


def to_plain_dict(cfg) -> dict[str, Any]:
    if isinstance(cfg, Mapping):
        return {key: to_plain_dict(value) for key, value in cfg.items()}
    if isinstance(cfg, list):
        return [to_plain_dict(item) for item in cfg]
    if isinstance(cfg, tuple):
        return tuple(to_plain_dict(item) for item in cfg)
    return cfg


def save_resolved_config(cfg, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(to_plain_dict(cfg), handle, sort_keys=False, allow_unicode=True)

