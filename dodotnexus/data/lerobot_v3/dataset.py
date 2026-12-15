from __future__ import annotations

from pathlib import Path

import torch

from data.episode import expand_action_delta_timestamps
from data.lerobot_v3.reader import LeRobotV3Reader


class LeRobotV3Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_root,
        delta_timestamps=None,
        image_transforms=None,
        pad_mode: str = "edge",
        preload_images: bool = False,
    ):
        self.dataset_root = Path(dataset_root)
        self.reader = LeRobotV3Reader(dataset_root, preload_images=preload_images)
        self.delta_timestamps = delta_timestamps or {}
        self.image_transforms = image_transforms
        self.pad_mode = pad_mode

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, idx: int) -> dict:
        row = self.reader.read_lowdim_row(idx)
        sample = {}
        for key, value in row.items():
            if key in {"task"}:
                sample[key] = value
            elif key in self.delta_timestamps:
                sample[key], sample[f"{key}_valid_mask"] = self.reader.read_window(
                    key, idx, self.delta_timestamps[key], pad_mode=self.pad_mode
                )
            else:
                sample[key] = _to_tensor_or_keep(value)
        for key, deltas in self.delta_timestamps.items():
            if key in sample or key in row:
                continue
            sample[key], sample[f"{key}_valid_mask"] = self.reader.read_window(key, idx, deltas, pad_mode=self.pad_mode)
        if self.image_transforms is not None:
            for key in list(sample.keys()):
                if key.startswith("observation.images."):
                    sample[key] = self.image_transforms(sample[key])
        return sample

    def get_stats(self) -> dict:
        return self.reader.get_stats()

    def get_features(self) -> dict:
        return self.reader.get_features()

    def get_fps(self) -> float:
        return self.reader.get_fps()


def build_delta_timestamps(cfg, *, action_horizon: int, fps: float) -> dict:
    raw = dict(getattr(cfg.data, "delta_timestamps", {}) or {})
    if "action" in raw:
        raw["action"] = expand_action_delta_timestamps(raw["action"], action_horizon=action_horizon, fps=fps)
    return raw


def _to_tensor_or_keep(value):
    if isinstance(value, str) or value is None:
        return value
    if torch.is_tensor(value):
        return value
    if hasattr(value, "flags") and not value.flags.writeable:
        value = value.copy()
    try:
        return torch.as_tensor(value)
    except Exception:
        return value
