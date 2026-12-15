from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write_text(text: str, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=path.parent, encoding="utf-8") as handle:
        handle.write(text)
        tmp_name = handle.name
    os.replace(tmp_name, path)


def atomic_write_json(obj, path) -> None:
    atomic_write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", path)


def resolve_checkpoint_path(path) -> Path:
    path = Path(path)
    if path.is_file() and path.name == "latest.txt":
        target = Path(path.read_text(encoding="utf-8").strip())
        if not target.is_absolute():
            target = path.parent / target
        return target.resolve()
    return path.resolve()


def update_latest_pointer(latest_path, target_path) -> None:
    latest_path = Path(latest_path)
    target_path = Path(target_path)
    try:
        text = os.path.relpath(target_path, latest_path.parent)
    except ValueError:
        text = str(target_path.resolve())
    atomic_write_text(text + "\n", latest_path)


def cleanup_old_checkpoints(ckpt_root, keep_last: int) -> None:
    if keep_last is None or keep_last <= 0:
        return
    ckpt_root = Path(ckpt_root)
    if not ckpt_root.exists():
        return
    ckpts = sorted(path for path in ckpt_root.iterdir() if path.is_dir() and path.name.startswith("step_"))
    for path in ckpts[:-keep_last]:
        shutil.rmtree(path)

