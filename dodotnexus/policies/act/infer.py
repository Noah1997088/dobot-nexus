from __future__ import annotations

from pathlib import Path

import torch

from policies.act.configuration_act import ActConfig
from policies.act.data_adapter_act import ActDataAdapter
from policies.act.modeling_act import build_act_policy


def infer(cfg, exp):
    extra = _load_extra_if_present(cfg, exp.runtime)
    act_cfg = ActConfig.from_dict(extra["act_config"]) if "act_config" in extra else ActConfig.from_cfg(cfg)
    adapter = ActDataAdapter(act_cfg)
    policy = build_act_policy(act_cfg, device=exp.runtime.device)
    checkpoint = getattr(cfg, "checkpoint", None)
    if checkpoint:
        extra = exp.runtime.load_checkpoint(policy, checkpoint)
        if "data_adapter" in extra:
            adapter.load_state_dict(extra["data_adapter"])
    policy.eval()
    obs = _fake_obs(act_cfg) if getattr(cfg.infer, "fake_obs", False) else {}
    batch = adapter.encode_obs(obs, device=exp.runtime.device)
    model_action = policy.select_action(batch)
    robot_action = adapter.decode_action(model_action)
    if exp.runtime.is_main_process:
        print(robot_action.detach().cpu())
    return robot_action


def _fake_obs(act_cfg: ActConfig) -> dict:
    obs = {act_cfg.state_key: torch.zeros(act_cfg.robot_state_dim)}
    for key in act_cfg.image_keys.values():
        obs[key] = torch.rand(3, *act_cfg.image_size)
    return obs


def _load_extra_if_present(cfg, runtime) -> dict:
    checkpoint = getattr(cfg, "checkpoint", None)
    if not checkpoint:
        return {}
    ckpt_dir = runtime.resolve_checkpoint_path(checkpoint)
    extra_path = Path(ckpt_dir) / "extra.pt"
    return torch.load(extra_path, map_location="cpu", weights_only=False) if extra_path.exists() else {}
