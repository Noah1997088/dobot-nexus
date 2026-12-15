from __future__ import annotations

import importlib


def import_from_string(path: str):
    if ":" not in path:
        raise ValueError(f"Import path must be module:object, got: {path}")
    module_name, object_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    try:
        return getattr(module, object_name)
    except AttributeError as exc:
        raise AttributeError(f"{object_name!r} not found in {module_name!r}") from exc

