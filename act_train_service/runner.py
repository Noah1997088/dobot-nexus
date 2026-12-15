from __future__ import annotations

import io
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time


def run(command: list[str], cwd: Path, work: Path, updates: dict[str, str], emit) -> int:
    env = os.environ.copy()
    env.update(updates)
    env["PYTHONUNBUFFERED"] = "1"
    stopped_at = None

    def stop(_signum, _frame):
        nonlocal stopped_at
        stopped_at = stopped_at or time.monotonic()

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    process = None
    streams = 2
    messages: queue.Queue = queue.Queue(maxsize=256)

    def collect(name, stream):
        try:
            for line in stream:
                line = line.rstrip("\r\n")
                if line:
                    messages.put((name, line))
        finally:
            messages.put((name, None))

    try:
        with (work / "train.log").open("a", encoding="utf-8", buffering=1) as log:
            process = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            for name in ("stdout", "stderr"):
                stream = io.TextIOWrapper(getattr(process, name), encoding="utf-8", errors="replace", newline="")
                threading.Thread(target=collect, args=(name, stream), daemon=True).start()
            sent = False
            while streams or process.poll() is None:
                if stopped_at and not sent:
                    os.killpg(process.pid, signal.SIGTERM)
                    sent = True
                if stopped_at and time.monotonic() - stopped_at >= 10:
                    os.killpg(process.pid, signal.SIGKILL)
                try:
                    name, line = messages.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is None:
                    streams -= 1
                else:
                    print(line, file=log)
                    emit("log", stage="train", stream=name, line=line)
            return 143 if stopped_at else process.wait()
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
