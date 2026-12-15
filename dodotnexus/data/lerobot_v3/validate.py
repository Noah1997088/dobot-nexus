from __future__ import annotations

from pathlib import Path


def validate_layout(dataset_root) -> None:
    root = Path(dataset_root)
    for rel in ["meta/info.json", "data"]:
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(f"Missing LeRobot v3 path: {path}")


def validate_info(info: dict) -> None:
    if "features" not in info:
        raise ValueError("meta/info.json must contain features")


def validate_stats(stats: dict, features: dict) -> None:
    if not isinstance(stats, dict):
        raise ValueError("stats must be a dict")


def validate_index_table(reader) -> None:
    if len(reader) == 0:
        raise ValueError("reader has no frames")
    reader.resolve_index(0)


def validate_sample(sample: dict, required_keys: list[str]) -> None:
    missing = [key for key in required_keys if key not in sample]
    if missing:
        raise KeyError(f"Sample missing keys: {missing}")

