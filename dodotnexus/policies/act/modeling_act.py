from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

import torch
import torch.utils.checkpoint
from torch import Tensor, nn
import torch.nn.functional as F
import torchvision.transforms as transforms

from core.base.policy import BasePolicy
from policies.act.configuration_act import ActConfig
from policies.act.detr.models import build_ACT_model


class ActPolicy(BasePolicy):
    def __init__(self, cfg: ActConfig):
        super().__init__()
        self.cfg = cfg
        self.model = build_ACT_model(_to_act_args(cfg))
        self.kl_weight = float(cfg.kl_weight)
        self.n_action_steps = cfg.n_action_steps
        self._cached_action_chunk: Tensor | None = None
        self._normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.gradient_checkpointing_enabled = False

    def forward(self, batch: dict[str, Any]) -> dict[str, Tensor]:
        qpos = batch["qpos"]
        images = self._normalize_images(batch["images"])
        actions = batch["actions"][:, : self.model.num_queries]
        is_pad = batch["is_pad"][:, : self.model.num_queries]
        if self.gradient_checkpointing_enabled and self.training:
            a_hat, _is_pad_hat, mu, logvar = torch.utils.checkpoint.checkpoint(
                self._forward_train_model,
                qpos,
                images,
                actions,
                is_pad,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        else:
            a_hat, _is_pad_hat, (mu, logvar) = self.model(qpos, images, None, actions, is_pad)
        total_kld, _dim_kld, _mean_kld = kl_divergence(mu, logvar)
        all_l1 = F.l1_loss(actions, a_hat, reduction="none")
        l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
        kl = total_kld[0]
        loss = l1 + kl * self.kl_weight
        return {"loss": loss, "l1": l1.detach(), "kl": kl.detach()}

    @torch.no_grad()
    def sample_action_chunk(self, batch: dict[str, Any]) -> Tensor:
        qpos = batch["qpos"]
        images = self._normalize_images(batch["images"])
        a_hat, _is_pad_hat, _latent = self.model(qpos, images, None)
        return a_hat[:, : self.n_action_steps]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any]) -> Tensor:
        if self._cached_action_chunk is None or self._cached_action_chunk.shape[1] == 0:
            self._cached_action_chunk = self.sample_action_chunk(batch)
        action = self._cached_action_chunk[:, 0]
        self._cached_action_chunk = self._cached_action_chunk[:, 1:]
        return action

    def reset(self) -> None:
        self._cached_action_chunk = None

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing_enabled = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing_enabled = False

    def load_weights(self, path: str | Path, *, strict: bool = True, map_location="cpu") -> None:
        state = torch.load(path, map_location=map_location, weights_only=False)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.load_state_dict(state, strict=strict)

    def _normalize_images(self, images: Tensor) -> Tensor:
        b, n, c, h, w = images.shape
        flat = images.reshape(b * n, c, h, w)
        flat = self._normalize(flat)
        return flat.reshape(b, n, c, h, w)

    def _forward_train_model(self, qpos: Tensor, images: Tensor, actions: Tensor, is_pad: Tensor):
        a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, images, None, actions, is_pad)
        return a_hat, is_pad_hat, mu, logvar


def build_act_policy(cfg: ActConfig, *, device: torch.device | str | None = None) -> BasePolicy:
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    policy = ActPolicy(cfg).to(target_device)
    return policy


def kl_divergence(mu: Tensor, logvar: Tensor):
    batch_size = mu.size(0)
    if batch_size == 0:
        raise ValueError("Empty batch is not supported")
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))
    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)
    return total_kld, dimension_wise_kld, mean_kld


def _to_act_args(cfg: ActConfig) -> Namespace:
    return Namespace(
        lr=1e-5,
        lr_backbone=1e-5,
        batch_size=1,
        weight_decay=1e-4,
        epochs=1,
        lr_drop=200,
        clip_max_norm=0.1,
        backbone=cfg.backbone,
        dilation=cfg.dilation,
        position_embedding=cfg.position_embedding,
        camera_names=cfg.camera_names,
        enc_layers=cfg.enc_layers,
        dec_layers=cfg.dec_layers,
        dim_feedforward=cfg.dim_feedforward,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        nheads=cfg.nheads,
        num_queries=cfg.action_horizon,
        pre_norm=cfg.pre_norm,
        masks=cfg.masks,
        eval=False,
        onscreen_render=False,
        ckpt_dir="",
        policy_class="ACT",
        task_name="",
        seed=0,
        num_epochs=1,
        kl_weight=cfg.kl_weight,
        chunk_size=cfg.action_horizon,
        temporal_agg=cfg.temporal_agg,
    )
