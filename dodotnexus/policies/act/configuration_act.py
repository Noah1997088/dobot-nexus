from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ActConfig:
    action_horizon: int = 100
    n_action_steps: int = 100
    robot_state_dim: int = 14
    robot_action_dim: int = 14
    image_size: tuple[int, int] = (480, 640)
    image_history_mode: str = "latest"
    image_keys: dict[str, str] = field(default_factory=dict)
    state_key: str = "observation.state"
    action_key: str = "action"

    backbone: str = "resnet18"
    hidden_dim: int = 512
    dim_feedforward: int = 3200
    enc_layers: int = 4
    dec_layers: int = 7
    nheads: int = 8
    dropout: float = 0.1
    pre_norm: bool = False
    masks: bool = False
    dilation: bool = False
    position_embedding: str = "sine"
    kl_weight: float = 10.0
    temporal_agg: bool = False

    @classmethod
    def from_cfg(cls, cfg) -> "ActConfig":
        return cls.from_dict(dict(getattr(cfg, "act", {}) or {}))

    @classmethod
    def from_dict(cls, data: dict) -> "ActConfig":
        data = dict(data)
        if "image_size" in data:
            data["image_size"] = tuple(data["image_size"])
        out = cls(**data)
        out.validate()
        return out

    def validate(self) -> None:
        if self.robot_state_dim != 14:
            raise ValueError("ACT currently expects robot_state_dim=14")
        if self.robot_action_dim != 14:
            raise ValueError("ACT currently expects robot_action_dim=14")
        if self.action_horizon <= 0:
            raise ValueError("action_horizon must be > 0")
        if self.n_action_steps <= 0 or self.n_action_steps > self.action_horizon:
            raise ValueError("n_action_steps must be in [1, action_horizon]")
        for name in ["hidden_dim", "dim_feedforward", "enc_layers", "dec_layers", "nheads"]:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if not self.image_keys:
            raise ValueError("act.image_keys must be non-empty")
        if self.image_history_mode not in {"latest", "keep_time"}:
            raise ValueError(f"Unsupported image_history_mode: {self.image_history_mode}")

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def camera_names(self) -> list[str]:
        return list(self.image_keys.keys())
