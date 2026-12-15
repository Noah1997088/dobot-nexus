from __future__ import annotations

from dataclasses import dataclass, field

import torch


class IdentityNormalizer:
    def fit(self, key, values) -> None:
        pass

    def update(self, key, values) -> None:
        pass

    def finalize(self) -> None:
        pass

    def normalize(self, key, x):
        return x

    def unnormalize(self, key, x):
        return x

    def state_dict(self) -> dict:
        return {"type": "identity"}

    def load_state_dict(self, state: dict) -> None:
        if state.get("type") != "identity":
            raise ValueError(f"Expected identity normalizer state, got {state.get('type')}")


@dataclass
class StandardNormalizer:
    eps: float = 1e-6
    mean: dict[str, torch.Tensor] = field(default_factory=dict)
    std: dict[str, torch.Tensor] = field(default_factory=dict)
    _count: dict[str, int] = field(default_factory=dict)
    _sum: dict[str, torch.Tensor] = field(default_factory=dict)
    _sum_sq: dict[str, torch.Tensor] = field(default_factory=dict)

    def update(self, key: str, values: torch.Tensor) -> None:
        values = torch.as_tensor(values, dtype=torch.float32)
        flat = values.reshape(-1, values.shape[-1])
        self._count[key] = self._count.get(key, 0) + flat.shape[0]
        self._sum[key] = self._sum.get(key, torch.zeros(flat.shape[-1])) + flat.sum(dim=0).cpu()
        self._sum_sq[key] = self._sum_sq.get(key, torch.zeros(flat.shape[-1])) + flat.square().sum(dim=0).cpu()

    def finalize(self) -> None:
        for key, count in self._count.items():
            mean = self._sum[key] / max(count, 1)
            var = self._sum_sq[key] / max(count, 1) - mean.square()
            self.mean[key] = mean
            self.std[key] = var.clamp_min(0.0).sqrt()

    def fit(self, key: str, values: torch.Tensor) -> None:
        self.update(key, values)
        self.finalize()

    def normalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        if key not in self.mean:
            return x
        mean = self.mean[key].to(device=x.device, dtype=x.dtype)
        std = self.std[key].to(device=x.device, dtype=x.dtype)
        return (x - mean) / (std + self.eps)

    def unnormalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        if key not in self.mean:
            return x
        mean = self.mean[key].to(device=x.device, dtype=x.dtype)
        std = self.std[key].to(device=x.device, dtype=x.dtype)
        return x * (std + self.eps) + mean

    def state_dict(self) -> dict:
        return {"type": "standard", "eps": self.eps, "mean": self.mean, "std": self.std}

    def load_state_dict(self, state: dict) -> None:
        if state.get("type") != "standard":
            raise ValueError(f"Expected standard normalizer state, got {state.get('type')}")
        self.eps = float(state.get("eps", self.eps))
        self.mean = state.get("mean", {})
        self.std = state.get("std", {})


@dataclass
class MinMaxNormalizer:
    eps: float = 1e-6
    min: dict[str, torch.Tensor] = field(default_factory=dict)
    max: dict[str, torch.Tensor] = field(default_factory=dict)

    def update(self, key: str, values: torch.Tensor) -> None:
        values = torch.as_tensor(values, dtype=torch.float32).reshape(-1, values.shape[-1])
        current_min = values.min(dim=0).values.cpu()
        current_max = values.max(dim=0).values.cpu()
        self.min[key] = current_min if key not in self.min else torch.minimum(self.min[key], current_min)
        self.max[key] = current_max if key not in self.max else torch.maximum(self.max[key], current_max)

    def finalize(self) -> None:
        pass

    def fit(self, key: str, values: torch.Tensor) -> None:
        self.update(key, values)

    def normalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        if key not in self.min:
            return x
        low = self.min[key].to(device=x.device, dtype=x.dtype)
        high = self.max[key].to(device=x.device, dtype=x.dtype)
        return 2 * (x - low) / (high - low + self.eps) - 1

    def unnormalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        if key not in self.min:
            return x
        low = self.min[key].to(device=x.device, dtype=x.dtype)
        high = self.max[key].to(device=x.device, dtype=x.dtype)
        return (x + 1) / 2 * (high - low + self.eps) + low

    def state_dict(self) -> dict:
        return {"type": "minmax", "eps": self.eps, "min": self.min, "max": self.max}

    def load_state_dict(self, state: dict) -> None:
        if state.get("type") != "minmax":
            raise ValueError(f"Expected minmax normalizer state, got {state.get('type')}")
        self.eps = float(state.get("eps", self.eps))
        self.min = state.get("min", {})
        self.max = state.get("max", {})


def build_normalizer(name: str):
    if name == "identity":
        return IdentityNormalizer()
    if name == "standard":
        return StandardNormalizer()
    if name in {"minmax", "min_max"}:
        return MinMaxNormalizer()
    raise ValueError(f"Unsupported normalizer: {name}")

