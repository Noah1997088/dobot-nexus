from __future__ import annotations

from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Dataset

from core.metrics import to_float_dict
from core.utils.io import cleanup_old_checkpoints, update_latest_pointer
from data.collate import flexible_collate
from data.lerobot_v3.dataset import LeRobotV3Dataset, build_delta_timestamps
from data.normalization import build_normalizer
from optim.builder import build_optimizer
from optim.scheduler import build_scheduler
from policies.act.configuration_act import ActConfig
from policies.act.data_adapter_act import ActDataAdapter
from policies.act.modeling_act import build_act_policy


def train(cfg, exp) -> None:
    act_cfg = ActConfig.from_cfg(cfg)
    adapter = ActDataAdapter(act_cfg, normalizer=build_normalizer(getattr(cfg.normalization, "type", "identity")))
    policy = build_act_policy(act_cfg, device=exp.runtime.device)
    if bool(getattr(cfg.train, "gradient_checkpointing", False)) and hasattr(policy, "gradient_checkpointing_enable"):
        policy.gradient_checkpointing_enable()
    dataset = build_dataset(cfg, act_cfg)
    loader = build_dataloader(cfg, dataset)
    prepare_normalizer(cfg, exp, adapter, dataset)
    optimizer = build_optimizer(cfg.optim, policy)
    scheduler = build_scheduler(cfg.scheduler, optimizer)
    policy, optimizer, loader, scheduler = exp.runtime.prepare(policy, optimizer, loader, scheduler)
    start_step = maybe_resume(cfg, exp.runtime, adapter)
    iterator = infinite_dataloader(loader)
    max_steps = int(cfg.train.max_steps)
    progress = build_progress_bar(
        start_step,
        max_steps,
        enabled=exp.runtime.is_main_process and bool(getattr(cfg.train, "progress_bar", True)),
    )
    last_time = time.perf_counter()
    data_time_accum = 0.0
    compute_time_accum = 0.0
    log_count = 0

    for step in range(start_step + 1, max_steps + 1):
        data_start = time.perf_counter()
        raw_batch = next(iterator)
        data_time = time.perf_counter() - data_start
        compute_start = time.perf_counter()
        with exp.runtime.accumulate(policy):
            batch = adapter.encode_train_batch(raw_batch, device=exp.runtime.device)
            out = policy(batch)
            exp.runtime.backward(out["loss"])
            if exp.runtime.sync_gradients:
                exp.runtime.clip_grad_norm_(policy.parameters(), float(cfg.train.grad_clip_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        compute_time = time.perf_counter() - compute_start
        data_time_accum += data_time
        compute_time_accum += compute_time
        log_count += 1
        progress.update(1)
        if step % int(cfg.train.log_every) == 0 or step == 1:
            now = time.perf_counter()
            elapsed = max(now - last_time, 1e-9)
            last_time = now
            metrics = {
                "loss": exp.runtime.reduce(out["loss"].detach(), reduction="mean"),
                "l1": exp.runtime.reduce(out["l1"], reduction="mean"),
                "kl": exp.runtime.reduce(out["kl"], reduction="mean"),
                "lr": optimizer.param_groups[0]["lr"],
                "steps_per_sec": int(cfg.train.log_every) / elapsed if step != 1 else 1.0 / elapsed,
                "data_time": data_time_accum / max(log_count, 1),
                "compute_time": compute_time_accum / max(log_count, 1),
            }
            if exp.runtime.is_main_process:
                metrics_float = to_float_dict(metrics)
                exp.logger.log(metrics_float, step, prefix="train")
                progress.set_postfix(
                    loss=f"{metrics_float['loss']:.4g}",
                    l1=f"{metrics_float['l1']:.4g}",
                    kl=f"{metrics_float['kl']:.4g}",
                    lr=f"{metrics_float['lr']:.2e}",
                    data=f"{metrics_float['data_time']:.3g}s",
                )
            data_time_accum = 0.0
            compute_time_accum = 0.0
            log_count = 0
        if should_save(step, cfg):
            save_checkpoint_bundle(cfg, exp, policy, adapter, act_cfg, step, to_float_dict({"loss": out["loss"].detach()}))
    progress.close()
    exp.logger.close()


def build_dataset(cfg, act_cfg: ActConfig):
    data_format = getattr(cfg.data, "format", "random")
    if data_format == "random":
        return RandomActDataset(act_cfg, length=int(getattr(cfg.data, "num_samples", 128)))
    if data_format == "lerobot_v3":
        probe = LeRobotV3Dataset(cfg.data.dataset_root, delta_timestamps={})
        deltas = build_delta_timestamps(cfg, action_horizon=act_cfg.action_horizon, fps=probe.get_fps())
        return LeRobotV3Dataset(
            cfg.data.dataset_root,
            delta_timestamps=deltas,
            pad_mode=getattr(cfg.data, "pad_mode", "edge"),
            preload_images=bool(getattr(cfg.data, "preload_images", False)),
        )
    raise ValueError(f"Unsupported data.format: {data_format}")


def build_dataloader(cfg, dataset):
    num_workers = int(getattr(cfg.data, "num_workers", 0))
    kwargs = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(getattr(cfg.data, "persistent_workers", True))
        kwargs["prefetch_factor"] = int(getattr(cfg.data, "prefetch_factor", 4))
    return DataLoader(
        dataset,
        batch_size=int(cfg.data.batch_size),
        shuffle=bool(getattr(cfg.data, "shuffle", True)),
        num_workers=num_workers,
        collate_fn=flexible_collate,
        drop_last=bool(getattr(cfg.data, "drop_last", True)),
        pin_memory=bool(getattr(cfg.data, "pin_memory", True)),
        **kwargs,
    )


def infinite_dataloader(loader):
    while True:
        yield from loader


def build_progress_bar(start_step: int, max_steps: int, *, enabled: bool):
    if not enabled:
        return _NullProgressBar()
    from tqdm.auto import tqdm

    return tqdm(total=max_steps, initial=start_step, desc="Training", dynamic_ncols=True, mininterval=1.0, leave=True)


class _NullProgressBar:
    def update(self, *_args, **_kwargs) -> None:
        pass

    def set_postfix(self, *_args, **_kwargs) -> None:
        pass

    def close(self) -> None:
        pass


def prepare_normalizer(cfg, exp, adapter: ActDataAdapter, dataset) -> None:
    stats_path = getattr(cfg.normalization, "stats_path", None)
    if stats_path:
        adapter.load_state_dict(torch.load(stats_path, map_location="cpu", weights_only=False))
        return
    if getattr(cfg.normalization, "type", "identity") == "identity":
        return
    adapter.fit(dataset)
    if exp.runtime.is_main_process:
        out = Path(exp.run_dir) / "normalizer" / "adapter_state.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(adapter.state_dict(), out)
    exp.runtime.wait_for_everyone()


def maybe_resume(cfg, runtime, adapter: ActDataAdapter) -> int:
    checkpoint = getattr(cfg, "checkpoint", None)
    if not checkpoint:
        return 0
    extra = runtime.load_training_state(checkpoint)
    if "data_adapter" in extra:
        adapter.load_state_dict(extra["data_adapter"])
    return int(extra.get("step", 0))


def save_checkpoint_bundle(cfg, exp, policy, adapter: ActDataAdapter, act_cfg: ActConfig, step: int, metrics: dict) -> None:
    ckpt_dir = Path(exp.run_dir) / "checkpoints" / f"step_{step:08d}"
    exp.runtime.save_training_state(ckpt_dir, extra_state={"step": step, "metrics": metrics, "data_adapter": adapter.state_dict()})
    exp.runtime.save_checkpoint(policy, ckpt_dir, extra_state={"step": step, "act_config": act_cfg.to_dict(), "data_adapter": adapter.state_dict()})
    if exp.runtime.is_main_process:
        root = Path(exp.run_dir) / "checkpoints"
        update_latest_pointer(root / "latest.txt", ckpt_dir)
        cleanup_old_checkpoints(root, int(getattr(cfg.train, "keep_last_checkpoints", 3)))


def should_save(step: int, cfg) -> bool:
    return step % int(cfg.train.save_every) == 0 or step == int(cfg.train.max_steps)


class RandomActDataset(Dataset):
    def __init__(self, cfg: ActConfig, length: int = 128):
        self.cfg = cfg
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        sample = {
            self.cfg.state_key: torch.randn(self.cfg.robot_state_dim),
            self.cfg.action_key: torch.randn(self.cfg.action_horizon, self.cfg.robot_action_dim),
            f"{self.cfg.action_key}_valid_mask": torch.ones(self.cfg.action_horizon, dtype=torch.bool),
        }
        for key in self.cfg.image_keys.values():
            sample[key] = torch.rand(3, *self.cfg.image_size)
        return sample

    def get_stats(self) -> dict:
        return {
            self.cfg.state_key: {"mean": torch.zeros(self.cfg.robot_state_dim), "std": torch.ones(self.cfg.robot_state_dim)},
            self.cfg.action_key: {"mean": torch.zeros(self.cfg.robot_action_dim), "std": torch.ones(self.cfg.robot_action_dim)},
        }
