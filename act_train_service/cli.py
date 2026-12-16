"""One-shot ACT BC job runner. stdout is reserved for JSONL events."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote

import yaml

from .runner import run
from .validation import InputError, job_id, resolve


PRESET = "act-bc"


def _emit_factory(identity: str | None):
    def emit(event: str, **fields) -> None:
        from datetime import datetime, timezone

        print(json.dumps({
            "event": event,
            "job_id": identity,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **fields,
        }, ensure_ascii=False), flush=True)

    return emit


def _roots() -> tuple[Path, Path]:
    service_root = Path(os.environ.get("ACT_SERVICE_ROOT", "/opt/dobot-nexus")).resolve()
    train_root = service_root / "dodotnexus"
    if not (train_root / "scripts" / "train.py").is_file():
        raise InputError("TRAIN_CODE_NOT_FOUND", str(train_root))
    template = service_root / "docker" / "act" / "act-legacy.yaml"
    if not template.is_file():
        raise InputError("CONFIG_TEMPLATE_NOT_FOUND", str(template))
    return train_root, template


def _write_config(template: Path, target: Path, params: dict, work: Path) -> None:
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    config["exp"]["name"] = "run"
    config["exp"]["output_dir"] = str(work / "artifacts")
    config["exp"]["auto_suffix"] = False
    config["data"]["dataset_root"] = params["source_dataset_path"]
    for key, section, field in (
        ("batch_size", "data", "batch_size"),
        ("num_workers", "data", "num_workers"),
        ("max_steps", "train", "max_steps"),
        ("save_every", "train", "save_every"),
        ("grad_accum_steps", "train", "grad_accum_steps"),
        ("lr", "optim", "lr"),
    ):
        if key in params:
            config[section][field] = params[key]
    if "max_steps" in params:
        config["scheduler"]["total_steps"] = params["max_steps"]
        config["scheduler"]["warmup_steps"] = min(config["scheduler"]["warmup_steps"], params["max_steps"])
    if "resume_from" in params:
        config["checkpoint"] = params["resume_from"]
    target.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _runtime(train_root: Path) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=train_root, text=True,
                                capture_output=True).stdout.strip()
    except FileNotFoundError:
        commit = ""
    return {"train_code_root": str(train_root), "train_code_commit": commit or None,
            "python": sys.version, "executable": sys.executable,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def _checkpoints(work: Path) -> list[Path]:
    root = work / "artifacts" / "run" / "checkpoints"
    return sorted(path for path in root.glob("step_*/model.pt") if path.is_file() and path.stat().st_size > 0)


def _upload(work: Path, checkpoints: list[Path], emit) -> None:
    if os.environ.get("NEXUS_OSS_DISABLE_UPLOAD") == "1":
        emit("oss_upload_skipped")
        return
    import boto3
    from botocore.config import Config

    job = quote(job_id(), safe="")
    client = boto3.client("s3", endpoint_url=os.environ["NEXUS_OSS_ENDPOINT"],
                          region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                          config=Config(s3={"addressing_style": "path"}))
    bucket = os.environ["NEXUS_OSS_BUCKET"]
    targets = [("checkpoint", path, f"act/checkpoints/{job}/{path.relative_to(work / 'artifacts').as_posix()}")
               for path in checkpoints]
    targets.append(("log", work / "train.log", f"act/train_logs/{job}/train.log"))
    for kind, path, key in targets:
        emit("upload_start", type=kind, oss_key=key)
        client.upload_file(str(path), bucket, key)
        emit("upload_file_done", type=kind, oss_key=key)
        emit("artifact", type=kind, oss_key=key)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    task = sub.add_parser("run-preset")
    task.add_argument("--preset", required=True)
    task.add_argument("--params-json", required=True)
    args = parser.parse_args(argv)
    identity = os.environ.get("NEXUS_JOB_ID")
    emit = _emit_factory(identity)
    emit("job_start", preset=args.preset)
    try:
        if args.preset != PRESET:
            raise InputError("UNKNOWN_PRESET", args.preset)
        identity = job_id()
        emit = _emit_factory(identity)
        params = resolve(args.params_json)
        train_root, template = _roots()
        output_root = Path(os.environ.get("NEXUS_OUTPUT_ROOT", "/outputs")).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        if params["dry_run"]:
            work = Path(tempfile.mkdtemp(prefix="dry-run-", dir=output_root))
        else:
            work = output_root / ("job-" + quote(identity, safe=""))
            try:
                work.mkdir()
            except FileExistsError as exc:
                raise InputError(
                    "DUPLICATE_JOB_ID",
                    f"NEXUS_JOB_ID {identity!r} already has an output directory; use a new job ID",
                ) from exc
        (work / "config").mkdir()
        config_path = work / "config" / "act_bc.yaml"
        _write_config(template, config_path, params, work)
        command = [sys.executable, "scripts/train.py", "--train_config", str(config_path)]
        resolved = {"argv": command, "cwd": str(train_root), "env": {}}
        (work / "config" / "command.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    except (InputError, OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        emit("error", error_code=getattr(exc, "code", "BUILD_PLAN_FAILED"), message=str(exc))
        emit("job_done", status="failed")
        return 2
    emit("dataset_ready", status="exists", dataset_root=params["source_dataset_path"])
    emit("job_start", resolved_params=params, resolved_commands=[resolved], resolved_runtime=_runtime(train_root))
    if params["dry_run"]:
        emit("job_done", status="success", dry_run=True)
        shutil.rmtree(work, ignore_errors=True)
        return 0
    emit("stage_start", stage="train")
    exit_code = run(command, train_root, work, resolved["env"], emit)
    checkpoints = _checkpoints(work) if exit_code == 0 else []
    status = "cancelled" if exit_code == 143 else "success" if checkpoints else "failed"
    if status == "failed":
        emit("error", error_code="PROCESS_EXITED_NONZERO" if exit_code else "CHECKPOINT_NOT_FOUND",
             message=f"ACT exit={exit_code}; expected checkpoints/step_*/model.pt")
    emit("stage_done", stage="train", status=status, exit_code=exit_code)
    result = {"schema_version": 1, "job_id": identity, "preset": PRESET, "status": status,
              "exit_code": exit_code, "artifacts": [str(path.relative_to(work)) for path in checkpoints]}
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    emit("job_done", **{key: result[key] for key in ("status", "exit_code", "artifacts")})
    if status != "cancelled" and (work / "train.log").is_file():
        try:
            _upload(work, checkpoints, emit)
        except Exception as exc:
            emit("error", error_code="OSS_UPLOAD_FAILED", message=str(exc))
    return 0 if status == "success" else 143 if status == "cancelled" else 1
