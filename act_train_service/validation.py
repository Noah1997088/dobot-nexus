from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import quote


class InputError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def job_id() -> str:
    value = os.environ.get("NEXUS_JOB_ID", "")
    if not value.strip() or len(quote(value, safe="")) > 240 or any(ord(char) < 32 for char in value):
        raise InputError("INVALID_JOB_ID", "Set NEXUS_JOB_ID to a nonempty business ID")
    return value


def resolve(raw: str) -> dict:
    try:
        params = json.loads(raw)
    except ValueError as exc:
        raise InputError("INVALID_PARAMS_JSON", str(exc)) from exc
    if not isinstance(params, dict):
        raise InputError("INVALID_PARAMS_JSON", "Expected a JSON object")
    allowed = {"dataset_name", "batch_size", "num_workers", "max_steps", "save_every", "grad_accum_steps", "lr", "gpu_ids", "resume_from", "dry_run"}
    unknown = params.keys() - allowed
    if unknown:
        raise InputError("PARAM_NOT_OVERRIDABLE", ", ".join(sorted(unknown)))
    name = params.get("dataset_name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}", name):
        raise InputError("INVALID_PARAMETER", "dataset_name must be a single dataset name")
    root = Path(os.environ.get("NEXUS_DATASET_ROOT", "/datasets")).resolve()
    dataset = (root / name).resolve()
    if not dataset.is_relative_to(root):
        raise InputError("INVALID_PATH", "Dataset is outside NEXUS_DATASET_ROOT")
    if not (dataset / "meta" / "info.json").is_file():
        raise InputError("DATASET_NOT_FOUND", str(dataset))
    params["source_dataset_path"] = str(dataset)
    for key, minimum in (("batch_size", 1), ("num_workers", 0), ("max_steps", 1), ("save_every", 1), ("grad_accum_steps", 1)):
        if key in params and (type(params[key]) is not int or params[key] < minimum):
            raise InputError("INVALID_PARAMETER", f"{key} must be an integer >= {minimum}")
    if "lr" in params and (type(params["lr"]) not in (int, float) or params["lr"] <= 0):
        raise InputError("INVALID_PARAMETER", "lr must be > 0")
    if type(params.get("dry_run", False)) is not bool:
        raise InputError("INVALID_PARAMETER", "dry_run must be boolean")
    gpu_ids = params.setdefault("gpu_ids", [0])
    if not isinstance(gpu_ids, list) or not gpu_ids or len(gpu_ids) != len(set(gpu_ids)) or any(type(item) is not int or item < 0 for item in gpu_ids):
        raise InputError("INVALID_GPU_IDS", "Expected unique nonnegative GPU indices")
    if len(gpu_ids) != 1:
        raise InputError("INVALID_GPU_IDS", "ACT image v1 supports exactly one GPU")
    resume = params.get("resume_from")
    if resume is not None:
        path = Path(resume)
        if not path.is_absolute() or not path.is_dir():
            raise InputError("CHECKPOINT_NOT_FOUND", str(resume))
        params["resume_from"] = str(path.resolve())
    return {"dry_run": False, **params}
