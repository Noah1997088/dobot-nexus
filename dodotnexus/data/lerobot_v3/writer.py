from __future__ import annotations

from pathlib import Path


class LeRobotV3Writer:
    def __init__(self, dataset_root, features, fps):
        self.dataset_root = Path(dataset_root)
        self.features = features
        self.fps = fps
        self.frames = []
        self.episodes = []
        self._current_start = 0

    def add_frame(self, frame: dict) -> None:
        self.frames.append(frame)

    def end_episode(self, task: str) -> None:
        length = len(self.frames) - self._current_start
        self.episodes.append({"episode_index": len(self.episodes), "offset": self._current_start, "length": length, "task": task})
        self._current_start = len(self.frames)

    def flush(self) -> None:
        self.write_metadata()

    def write_metadata(self) -> None:
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        raise NotImplementedError("LeRobotV3Writer metadata skeleton is present; parquet/video writing is not implemented in v0.")

