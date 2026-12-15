from __future__ import annotations

import torch
import torch.nn.functional as F


def resize_image_tensor(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    original_shape = image.shape
    if image.ndim == 3:
        image = image.unsqueeze(0)
        squeeze = True
    elif image.ndim == 4:
        squeeze = False
    elif image.ndim == 5:
        b, t, c, h, w = image.shape
        image = image.reshape(b * t, c, h, w)
        squeeze = False
    else:
        raise ValueError(f"Expected image shape [C,H,W], [B,C,H,W], or [B,T,C,H,W], got {original_shape}")
    image = F.interpolate(image.float(), size=size, mode="bilinear", align_corners=False)
    if len(original_shape) == 5:
        image = image.reshape(original_shape[0], original_shape[1], image.shape[-3], size[0], size[1])
    if squeeze:
        image = image.squeeze(0)
    return image


def normalize_image(image: torch.Tensor, mean=None, std=None) -> torch.Tensor:
    image = image.float()
    if image.max() > 2.0:
        image = image / 255.0
    if mean is None or std is None:
        return image
    mean_t = torch.as_tensor(mean, device=image.device, dtype=image.dtype).view(-1, 1, 1)
    std_t = torch.as_tensor(std, device=image.device, dtype=image.dtype).view(-1, 1, 1)
    return (image - mean_t) / std_t


def pad_last_dim(x: torch.Tensor, target_dim: int, value: float = 0.0) -> torch.Tensor:
    if x.shape[-1] > target_dim:
        raise ValueError(f"Cannot pad shape {tuple(x.shape)} to smaller target_dim={target_dim}")
    if x.shape[-1] == target_dim:
        return x
    pad = torch.full((*x.shape[:-1], target_dim - x.shape[-1]), value, device=x.device, dtype=x.dtype)
    return torch.cat([x, pad], dim=-1)


def make_dim_mask(shape: tuple[int, ...], valid_dim: int, target_dim: int) -> torch.Tensor:
    if valid_dim > target_dim:
        raise ValueError(f"valid_dim={valid_dim} exceeds target_dim={target_dim}")
    mask = torch.zeros(*shape[:-1], target_dim, dtype=torch.bool)
    mask[..., :valid_dim] = True
    return mask


def select_image_history(image: torch.Tensor, mode: str = "latest") -> torch.Tensor:
    if mode == "latest":
        return image[:, -1] if image.ndim == 5 else image
    if mode == "keep_time":
        return image
    if mode == "stack_time_as_views":
        return image
    raise ValueError(f"Unsupported image_history_mode: {mode}")

