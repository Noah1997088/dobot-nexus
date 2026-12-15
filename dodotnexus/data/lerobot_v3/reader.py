from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any

import torch

from data.episode import timestamps_to_frame_offsets
from data.lerobot_v3.metadata import load_info, load_stats, load_tasks, resolve_features, resolve_fps


@dataclass(frozen=True)
class FrameLocator:
    global_index: int
    episode_index: int
    frame_index: int
    timestamp: float
    task_index: int | None
    task: str | None
    data_file: Path
    data_row: int
    video_files: dict[str, Path]
    video_frame_indices: dict[str, int]


class LeRobotV3Reader:
    def __init__(self, dataset_root: str | Path, *, preload_images: bool = False):
        self.dataset_root = Path(dataset_root)
        self.info = load_info(self.dataset_root)
        self.stats = load_stats(self.dataset_root)
        self.features = resolve_features(self.info)
        self.fps = resolve_fps(self.info)
        self.tasks = _tasks_by_index(load_tasks(self.dataset_root))
        self._image_cache: dict[tuple[str, int], torch.Tensor] = {}
        self._frames = self._load_data_frames()
        self._locators = self._build_locators()
        if preload_images:
            self._preload_image_cache()

    def __len__(self) -> int:
        return len(self._locators)

    def resolve_index(self, global_index: int) -> FrameLocator:
        if global_index < 0 or global_index >= len(self._locators):
            raise IndexError(f"global_index={global_index} outside [0, {len(self._locators)})")
        return self._locators[global_index]

    def read_lowdim_row(self, global_index: int) -> dict[str, Any]:
        locator = self.resolve_index(global_index)
        row = self._frames[locator.global_index]["row"].copy()
        row["task"] = locator.task
        return row

    def read_video_frame(self, key: str, global_index: int):
        cache_key = (key, global_index)
        if cache_key in self._image_cache:
            return self._image_cache[cache_key]
        return self._read_video_frame_uncached(key, global_index)

    def _read_video_frame_uncached(self, key: str, global_index: int):
        locator = self.resolve_index(global_index)
        row_value = self._frames[locator.global_index]["row"].get(key)
        if _is_embedded_image(row_value):
            return _decode_image_bytes(row_value["bytes"])
        if isinstance(row_value, str) and row_value:
            path = self.dataset_root / row_value
            if path.is_file() and path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
                return _read_image_file(path)
        if key not in locator.video_files:
            raise KeyError(f"Video key {key!r} not found for global_index={global_index}")
        try:
            import imageio.v3 as iio
        except ImportError as exc:
            raise ImportError("Reading video frames requires imageio") from exc
        frame = iio.imread(locator.video_files[key], index=locator.video_frame_indices[key])
        return torch.as_tensor(frame).permute(2, 0, 1)

    def _preload_image_cache(self) -> None:
        image_keys = [key for key in self.features if key.startswith("observation.images.")]
        for global_index in range(len(self)):
            for key in image_keys:
                self._image_cache[(key, global_index)] = self._read_video_frame_uncached(key, global_index)

    def read_window(self, key: str, center_index: int, delta_timestamps: list[float], pad_mode: str = "edge"):
        center = self.resolve_index(center_index)
        offsets = timestamps_to_frame_offsets(delta_timestamps, self.fps)
        values = []
        valid = []
        for offset in offsets:
            target = center_index + offset
            is_valid = 0 <= target < len(self) and self.resolve_index(target).episode_index == center.episode_index
            valid.append(is_valid)
            if not is_valid:
                if pad_mode not in {"edge", "clamp"}:
                    raise IndexError(f"Window for key={key} crosses episode boundary at index={target}")
                target = _clamp_to_episode(self._locators, center, target)
            if key.startswith("observation.images."):
                values.append(self.read_video_frame(key, target))
            else:
                values.append(_to_tensor(self.read_lowdim_row(target)[key]))
        return torch.stack(values), torch.tensor(valid, dtype=torch.bool)

    def close(self) -> None:
        pass

    def get_stats(self) -> dict:
        return self.stats

    def get_features(self) -> dict:
        return self.features

    def get_fps(self) -> float:
        return self.fps

    def _load_data_frames(self) -> list[dict[str, Any]]:
        pd = _require_pandas()
        paths = sorted((self.dataset_root / "data").glob("**/*.parquet"))
        frames = []
        for path in paths:
            table = pd.read_parquet(path)
            for row_index, row in table.iterrows():
                frames.append({"file": path, "row_index": int(row_index), "row": row.to_dict()})
        return frames

    def _build_locators(self) -> list[FrameLocator]:
        locators = []
        for global_index, item in enumerate(self._frames):
            row = item["row"]
            episode_index = int(row.get("episode_index", 0))
            frame_index = int(row.get("frame_index", global_index))
            task_index = _optional_int(row.get("task_index"))
            locators.append(
                FrameLocator(
                    global_index=global_index,
                    episode_index=episode_index,
                    frame_index=frame_index,
                    timestamp=float(row.get("timestamp", frame_index / self.fps)),
                    task_index=task_index,
                    task=self.tasks.get(task_index),
                    data_file=item["file"],
                    data_row=item["row_index"],
                    video_files=self._video_files_for_row(row),
                    video_frame_indices=self._video_indices_for_row(row, frame_index),
                )
            )
        return locators

    def _video_files_for_row(self, row: dict[str, Any]) -> dict[str, Path]:
        out = {}
        for key in self.features:
            if not key.startswith("observation.images."):
                continue
            value = row.get(key)
            if _is_embedded_image(value):
                continue
            if isinstance(value, str) and value:
                out[key] = self.dataset_root / value
                continue
            candidates = sorted((self.dataset_root / "videos" / key).glob("**/*.mp4"))
            if candidates:
                out[key] = candidates[0]
        return out

    def _video_indices_for_row(self, row: dict[str, Any], frame_index: int) -> dict[str, int]:
        out = {}
        for key in self._video_files_for_row(row):
            value = row.get(f"{key}.frame_index", row.get(f"{key}_frame_index", frame_index))
            out[key] = int(value)
        return out


def _tasks_by_index(rows: list[dict[str, Any]]) -> dict[int | None, str]:
    out = {}
    for row in rows:
        index = _optional_int(row.get("task_index", row.get("index")))
        task = row.get("task") or row.get("name") or row.get("description")
        if task is not None:
            out[index] = str(task)
    return out


def _optional_int(value) -> int | None:
    if value is None:
        return None
    try:
        if value != value:
            return None
    except TypeError:
        pass
    return int(value)


def _clamp_to_episode(locators: list[FrameLocator], center: FrameLocator, target: int) -> int:
    indices = [loc.global_index for loc in locators if loc.episode_index == center.episode_index]
    return min(max(target, indices[0]), indices[-1])


def _to_tensor(value) -> torch.Tensor:
    if torch.is_tensor(value):
        return value
    if hasattr(value, "flags") and not value.flags.writeable:
        value = value.copy()
    return torch.as_tensor(value)


def _is_embedded_image(value) -> bool:
    return isinstance(value, dict) and isinstance(value.get("bytes"), (bytes, bytearray))


def _decode_image_bytes(data: bytes | bytearray) -> torch.Tensor:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Reading embedded image bytes requires pillow") from exc
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return _pil_to_chw_tensor(image)


def _read_image_file(path: Path) -> torch.Tensor:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Reading image files requires pillow") from exc
    image = Image.open(path).convert("RGB")
    return _pil_to_chw_tensor(image)


def _pil_to_chw_tensor(image) -> torch.Tensor:
    import numpy as np

    array = np.asarray(image).copy()
    return torch.as_tensor(array).permute(2, 0, 1)


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("Reading LeRobot v3 parquet data requires pandas and pyarrow") from exc
    return pd
