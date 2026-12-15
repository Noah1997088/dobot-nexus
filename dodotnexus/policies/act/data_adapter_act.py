from __future__ import annotations

from typing import Any

import torch

from core.base.data_adapter import BaseDataAdapter
from core.utils.tree import tree_to_device
from data.normalization import build_normalizer
from data.transforms import resize_image_tensor, select_image_history
from policies.act.configuration_act import ActConfig


class ActDataAdapter(BaseDataAdapter):
    def __init__(self, cfg: ActConfig, normalizer=None):
        self.cfg = cfg
        self.normalizer = normalizer or build_normalizer("identity")

    def encode_train_batch(self, raw_batch: dict[str, Any], device=None) -> dict[str, Any]:
        qpos = self._encode_state(raw_batch)
        images = self._encode_images(raw_batch)
        actions, is_pad = self._encode_actions(raw_batch)
        batch = {"qpos": qpos, "images": images, "actions": actions, "is_pad": is_pad}
        return tree_to_device(batch, device) if device is not None else batch

    def encode_obs(self, obs: dict[str, Any], device=None) -> dict[str, Any]:
        batch = {"qpos": self._encode_state(obs), "images": self._encode_images(obs)}
        return tree_to_device(batch, device) if device is not None else batch

    def decode_action(self, model_action) -> torch.Tensor:
        action = torch.as_tensor(model_action)[..., : self.cfg.robot_action_dim]
        return self.normalizer.unnormalize(self.cfg.action_key, action)

    def decode_gt_action(self, raw_batch_or_encoded_batch) -> torch.Tensor:
        if "actions" in raw_batch_or_encoded_batch:
            action = raw_batch_or_encoded_batch["actions"][..., : self.cfg.robot_action_dim]
            return self.normalizer.unnormalize(self.cfg.action_key, action)
        action = torch.as_tensor(self._get_by_dotted_key(raw_batch_or_encoded_batch, self.cfg.action_key)).float()
        return action[..., : self.cfg.robot_action_dim]

    def fit(self, dataset) -> None:
        stats = dataset.get_stats() if hasattr(dataset, "get_stats") else {}
        if self._load_stats(stats):
            return
        for sample in dataset:
            state = torch.as_tensor(self._get_by_dotted_key(sample, self.cfg.state_key)).float()[..., : self.cfg.robot_state_dim]
            action = torch.as_tensor(self._get_by_dotted_key(sample, self.cfg.action_key)).float()[..., : self.cfg.robot_action_dim]
            self.normalizer.update(self.cfg.state_key, state)
            self.normalizer.update(self.cfg.action_key, action)
        self.normalizer.finalize()

    def state_dict(self) -> dict[str, Any]:
        return {
            "adapter_version": 1,
            "normalizer": self.normalizer.state_dict(),
            "robot_state_dim": self.cfg.robot_state_dim,
            "robot_action_dim": self.cfg.robot_action_dim,
            "action_horizon": self.cfg.action_horizon,
            "image_size": self.cfg.image_size,
            "camera_names": self.cfg.camera_names,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key in ["robot_state_dim", "robot_action_dim", "action_horizon", "camera_names"]:
            expected = getattr(self.cfg, key) if key != "camera_names" else self.cfg.camera_names
            actual = state.get(key)
            if actual != expected:
                raise ValueError(f"Adapter {key} mismatch: checkpoint={actual}, config={expected}")
        normalizer_state = state.get("normalizer", {"type": "identity"})
        self.normalizer = build_normalizer(normalizer_state.get("type", "identity"))
        self.normalizer.load_state_dict(normalizer_state)

    def _encode_state(self, batch) -> torch.Tensor:
        state = torch.as_tensor(self._get_by_dotted_key(batch, self.cfg.state_key)).float()
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim == 3:
            state = state[:, -1]
        if state.shape[-1] < self.cfg.robot_state_dim:
            raise ValueError(f"State dim {state.shape[-1]} is smaller than robot_state_dim={self.cfg.robot_state_dim}")
        state = state[..., : self.cfg.robot_state_dim]
        return self.normalizer.normalize(self.cfg.state_key, state)

    def _encode_actions(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        actions = torch.as_tensor(self._get_by_dotted_key(batch, self.cfg.action_key)).float()
        if actions.ndim == 2:
            actions = actions.unsqueeze(0)
        if actions.ndim != 3:
            raise ValueError(f"Actions must have shape [B,H,D], got {tuple(actions.shape)}")
        if actions.shape[1] != self.cfg.action_horizon:
            raise ValueError(f"Action horizon mismatch: got {actions.shape[1]}, expected {self.cfg.action_horizon}")
        if actions.shape[-1] < self.cfg.robot_action_dim:
            raise ValueError(f"Action dim {actions.shape[-1]} is smaller than robot_action_dim={self.cfg.robot_action_dim}")
        actions = actions[..., : self.cfg.robot_action_dim]
        actions = self.normalizer.normalize(self.cfg.action_key, actions)
        valid = batch.get(f"{self.cfg.action_key}_valid_mask") if isinstance(batch, dict) else None
        if valid is None:
            is_pad = torch.zeros(actions.shape[:2], dtype=torch.bool)
        else:
            valid = torch.as_tensor(valid).bool()
            if valid.ndim == 1:
                valid = valid.unsqueeze(0)
            is_pad = ~valid[:, : self.cfg.action_horizon]
        return actions, is_pad

    def _encode_images(self, batch) -> torch.Tensor:
        images = []
        for _, key in self.cfg.image_keys.items():
            image = torch.as_tensor(self._get_by_dotted_key(batch, key)).float()
            image = _ensure_image_batch(image)
            image = select_image_history(image, self.cfg.image_history_mode)
            image = resize_image_tensor(image, self.cfg.image_size)
            image = _to_unit_range(image)
            images.append(image)
        return torch.stack(images, dim=1)

    def _get_by_dotted_key(self, data, key: str):
        if isinstance(data, dict) and key in data:
            return data[key]
        value = data
        for part in key.split("."):
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                raise KeyError(f"Missing key {key!r} while resolving part {part!r}")
        return value

    def _load_stats(self, stats: dict) -> bool:
        loaded = False
        for key in [self.cfg.state_key, self.cfg.action_key]:
            item = stats.get(key)
            if isinstance(item, dict) and "mean" in item and "std" in item and hasattr(self.normalizer, "mean"):
                self.normalizer.mean[key] = torch.as_tensor(item["mean"]).float()
                self.normalizer.std[key] = torch.as_tensor(item["std"]).float()
                loaded = True
        return loaded


def _ensure_image_batch(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 3:
        return image.unsqueeze(0)
    if image.ndim in {4, 5}:
        return image
    raise ValueError(f"Unsupported image shape: {tuple(image.shape)}")


def _to_unit_range(image: torch.Tensor) -> torch.Tensor:
    image = image.float()
    if image.max() > 2.0:
        image = image / 255.0
    if image.min() < 0.0:
        image = (image + 1.0) / 2.0
    return image.clamp(0.0, 1.0)
