from __future__ import annotations

import json
from pathlib import Path


def load_info(dataset_root: str | Path) -> dict:
    return _load_json(Path(dataset_root) / "meta" / "info.json")


def load_stats(dataset_root: str | Path) -> dict:
    path = Path(dataset_root) / "meta" / "stats.json"
    return _load_json(path) if path.exists() else {}


def load_tasks(dataset_root: str | Path):
    root = Path(dataset_root)
    parquet_path = root / "meta" / "tasks.parquet"
    jsonl_path = root / "meta" / "tasks.jsonl"
    if parquet_path.exists():
        pd = _require_pandas()
        table = pd.read_parquet(parquet_path)
        if not {"task", "name", "description"}.intersection(table.columns):
            table = table.reset_index(names="task")
        return table.to_dict("records")
    if jsonl_path.exists():
        return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return []


def load_episodes(dataset_root: str | Path):
    root = Path(dataset_root)
    paths = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    if not paths:
        return []
    pd = _require_pandas()
    frames = [pd.read_parquet(path) for path in paths]
    return pd.concat(frames, ignore_index=True).to_dict("records")


def resolve_features(info: dict) -> dict:
    return info.get("features", {})


def resolve_fps(info: dict) -> float:
    return float(info.get("fps", info.get("video_fps", 30.0)))


def resolve_path_templates(info: dict) -> dict:
    return info.get("data_path_templates", info.get("path_templates", {}))


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("Reading LeRobot v3 parquet metadata requires pandas and pyarrow") from exc
    return pd
