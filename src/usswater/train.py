"""Training with the paper's settings (Section 2.3).

Defaults: Adam, learning rate 1e-4, BCE + Dice loss, 60 epochs, batch size 8, 512x512 input,
flips / +-15 degree rotation / +-10% brightness augmentation, 0.5 threshold.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import WaterTiles
from .evaluate import benchmark_speed, evaluate
from .losses import BCEDiceLoss
from .metadata import load_metadata
from .metrics import MetricAccumulator
from .models import build_model, count_parameters
from .predict import forward_padded, pick_device, save_checkpoint
from .splits import add_validation, files_for, load_split


@dataclass
class TrainConfig:
    data_root: str = "data/uss-water"
    split: str = "random_image_v1"
    model: str = "unetplus"
    epochs: int = 60
    batch_size: int = 8
    lr: float = 1e-4
    input_size: int = 512
    normalize: str = "imagenet"
    pretrained: bool = True
    val_frac: float = 0.0  # paper: no validation set (train on the full 90%)
    val_by_site: bool = False
    scheduler: str = "none"  # "none" (paper) or "cosine"
    optimizer: str = "adam"  # "adam" (paper) or "adamw"
    weight_decay: float = 0.0
    augment: str = "paper"  # "paper" or "strong" (adds 90-degree turns and colour jitter)
    crop_size: int = 0  # >0: train on random crops of the resized tile (same pixel scale, less compute)
    tta: bool = False  # evaluate with flip test-time augmentation
    val_every: int = 1  # validate every n epochs (and after the last one)
    run_test: bool = True  # False: model-selection run, report validation only and never touch the test set
    threads: int = 0  # >0: torch CPU threads
    resume: bool = True  # continue from out_dir/state.pt if a previous run was interrupted
    amp: bool = True  # mixed precision on CUDA
    workers: int = 2
    seed: int = 42
    out_dir: str = "runs/unetplus"
    limit: int = 0  # >0: use only this many train/test tiles (smoke tests)
    device: str | None = None
    extra: dict = field(default_factory=dict)


_RUNTIME_ONLY = ("resume", "threads", "workers", "device")  # may change between a run and its resume


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _quick_val(model, loader, device) -> float:
    model.eval()
    acc = MetricAccumulator()
    for b in loader:
        logits = forward_padded(model, b["image"].to(device))
        acc.update(torch.sigmoid(logits) > 0.5, b["mask"].to(device) > 0.5)
    return acc.compute()["micro_iou"]


def train(cfg: TrainConfig, split: pd.DataFrame | None = None, progress: bool = True) -> dict:
    """Train, then evaluate on the test split. Returns a results dict (also written to out_dir).

    ``split`` overrides ``cfg.split`` with an already-loaded split table.
    """
    seed_everything(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    device = pick_device(cfg.device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    split = load_split(cfg.split) if split is None else split
    split = add_validation(split, cfg.val_frac, seed=cfg.seed, by_site=cfg.val_by_site)
    train_files, val_files, test_files = (files_for(split, s) for s in ("train", "val", "test"))
    if cfg.limit:
        rng = random.Random(cfg.seed)
        train_files = rng.sample(train_files, min(cfg.limit, len(train_files)))
        test_files = rng.sample(test_files, min(max(2, cfg.limit // 4), len(test_files)))
        val_files = val_files[: max(0, min(len(val_files), cfg.limit // 4))]

    train_ds = WaterTiles(cfg.data_root, train_files, cfg.input_size, augment=cfg.augment, normalize=cfg.normalize,
                          crop_size=cfg.crop_size)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.workers,
                        pin_memory=device.type == "cuda", drop_last=len(train_ds) > cfg.batch_size,
                        persistent_workers=cfg.workers > 0)
    val_loader = None
    if val_files:
        val_ds = WaterTiles(cfg.data_root, val_files, cfg.input_size, normalize=cfg.normalize)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.workers)

    model = build_model(cfg.model, pretrained=cfg.pretrained).to(device)
    opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg.optimizer]
    opt = opt_cls(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs) if cfg.scheduler == "cosine" else None
    loss_fn = BCEDiceLoss()
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt_cfg = {"model": cfg.model, "input_size": cfg.input_size, "normalize": cfg.normalize,
                "split": cfg.split, "train_config": asdict(cfg)}

    print(f"model={cfg.model} params={count_parameters(model)/1e6:.2f}M device={device} "
          f"train={len(train_files)} val={len(val_files)} test={len(test_files)}")
    history, best_iou, t_start, first = [], -1.0, time.time(), 1
    state_path = out / "state.pt"
    if cfg.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        same = lambda c: {k: v for k, v in c.items() if k not in _RUNTIME_ONLY}  # noqa: E731
        if same(st["config"]) == same(asdict(cfg)):
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["optimizer"])
            if sched and st.get("scheduler"):
                sched.load_state_dict(st["scheduler"])
            history, best_iou, first = st["history"], st["best_iou"], st["epoch"] + 1
            t_start -= 60 * (history[-1]["minutes"] if history else 0)
            print(f"resuming after epoch {st['epoch']}")
        else:
            print("state.pt is from a different configuration; starting over")
    for epoch in range(first, cfg.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for b in tqdm(loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False, disable=not progress):
            x, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, n = total + loss.item() * len(x), n + len(x)
        if sched:
            sched.step()
        row = {"epoch": epoch, "train_loss": total / max(n, 1), "lr": opt.param_groups[0]["lr"],
               "minutes": (time.time() - t_start) / 60}
        if val_loader is not None and (epoch % cfg.val_every == 0 or epoch == cfg.epochs):
            row["val_iou"] = _quick_val(model, val_loader, device)
            if row["val_iou"] > best_iou:
                best_iou = row["val_iou"]
                save_checkpoint(out / "best.pt", model, ckpt_cfg, {"epoch": epoch})
        history.append(row)
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        tmp = out / "state.tmp"  # resumable state, written atomically after every epoch
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict() if sched else None, "epoch": epoch, "history": history,
                    "best_iou": best_iou, "config": asdict(cfg)}, tmp)
        tmp.replace(state_path)
    save_checkpoint(out / "last.pt", model, ckpt_cfg, {"epoch": cfg.epochs})
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    if not cfg.run_test:
        vals = [r["val_iou"] for r in history if "val_iou" in r]
        results = {"model": cfg.model, "params_M": count_parameters(model) / 1e6,
                   "val_iou_last": vals[-1] if vals else None, "val_iou_best": max(vals) if vals else None,
                   "train_minutes": history[-1]["minutes"] if history else None, "config": asdict(cfg)}
        (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
        return results

    # Paper protocol: report the final model. With a validation set, report the best one instead.
    final = out / ("best.pt" if val_loader is not None else "last.pt")
    if val_loader is not None:
        from .predict import load_checkpoint

        model, _ = load_checkpoint(final, device)
    try:
        meta = load_metadata()
    except FileNotFoundError:
        meta = None
    summary, per_tile, per_cat = evaluate(model, cfg.data_root, test_files, cfg.input_size,
                                          cfg.normalize, meta=meta, progress=progress, tta=cfg.tta)
    speed = benchmark_speed(model, input_size=cfg.input_size)
    results = {"model": cfg.model, "checkpoint": str(final), "params_M": count_parameters(model) / 1e6,
               "train_minutes": history[-1]["minutes"] if history else None, **summary, **speed,
               "config": asdict(cfg)}
    per_tile.to_csv(out / "test_per_tile.csv", index=False)
    if len(per_cat):
        per_cat.to_csv(out / "test_per_category.csv")
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    return results
