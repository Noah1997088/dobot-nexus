from __future__ import annotations

import torch


def timestamps_to_frame_offsets(delta_timestamps: list[float], fps: float) -> list[int]:
    return [int(round(delta * fps)) for delta in delta_timestamps]


def expand_action_delta_timestamps(value, *, action_horizon: int, fps: float) -> list[float]:
    if value is None or value == "auto":
        return [i / fps for i in range(action_horizon)]
    return list(value)


def get_window(array, start: int, length: int, pad_mode: str = "edge"):
    return get_window_by_indices(array, list(range(start, start + length)), pad_mode=pad_mode)


def get_window_by_indices(array, indices: list[int], pad_mode: str = "edge"):
    length = len(array)
    values = []
    mask = []
    for index in indices:
        valid = 0 <= index < length
        mask.append(valid)
        if valid:
            values.append(array[index])
        elif pad_mode in {"edge", "clamp"}:
            clamped = min(max(index, 0), length - 1)
            values.append(array[clamped])
        else:
            raise IndexError(f"Window index {index} is outside [0, {length})")
    stacked = torch.stack(values) if torch.is_tensor(values[0]) else values
    return stacked, torch.tensor(mask, dtype=torch.bool)


def build_action_horizon(actions, start: int, horizon: int, pad_mode: str = "edge"):
    return get_window(actions, start, horizon, pad_mode=pad_mode)

