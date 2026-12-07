"""Evaluate a model on a split at full tile resolution, and measure speed / GPU memory."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .data import find_mask, read_image, read_mask
from .metrics import MetricAccumulator
from .predict import predict_patches, to_mask


def evaluate(
    model: torch.nn.Module,
    data_root: str | Path,
    filenames: list[str],
    input_size: int = 512,
    normalize: str = "imagenet",
    threshold: float = 0.5,
    meta: pd.DataFrame | None = None,
    progress: bool = True,
    tta: bool = False,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Returns (summary, per_tile, per_category).

    Each tile is predicted with the paper's pipeline (resize to ``input_size``, predict, resize back)
    and scored against its original-resolution mask.
    """
    root = Path(data_root)
    model.eval()
    device = next(model.parameters()).device
    info = meta.set_index("filename") if meta is not None else None
    acc = MetricAccumulator()
    for name in tqdm(filenames, desc="evaluate", disable=not progress):
        image = read_image(root / "images" / name)
        target = read_mask(find_mask(root / "masks", name))
        if target.shape != image.shape[:2]:
            from PIL import Image

            target = np.asarray(Image.fromarray(target).resize((image.shape[1], image.shape[0]), Image.NEAREST))
        prob = predict_patches(model, image, input_size=input_size, normalize=normalize, device=device, tta=tta)
        extra = {}
        if info is not None and name in info.index:
            extra = {"category": info.at[name, "category"], "state": info.at[name, "state"],
                     "site_id": int(info.at[name, "site_id"])}
        acc.update(to_mask(prob, threshold), target, name=name, **extra)
    summary = acc.compute()
    per_tile = pd.DataFrame(acc.per_tile)
    per_cat = pd.DataFrame()
    if "category" in per_tile:
        rows = []
        for cat, g in per_tile.groupby("category"):
            sub = MetricAccumulator(tp=g.tp.sum(), fp=g.fp.sum(), fn=g.fn.sum(), tn=g.tn.sum())
            s = sub.compute()
            rows.append({"category": cat, "tiles": len(g), "iou": s["micro_iou"], "f1": s["micro_f1"],
                         "precision": s["micro_precision"], "recall": s["micro_recall"]})
        per_cat = pd.DataFrame(rows).set_index("category")
    return summary, per_tile, per_cat


@torch.no_grad()
def benchmark_speed(
    model: torch.nn.Module,
    tile: int = 1000,
    input_size: int = 512,
    n: int = 30,
    warmup: int = 5,
) -> dict:
    """Tiles per second for the full pipeline on one 1000x1000 tile (resize, model, resize back),
    batch size 1, plus peak GPU memory when running on CUDA."""
    device = next(model.parameters()).device
    model.eval()
    image = np.random.default_rng(0).integers(0, 255, (tile, tile, 3), dtype=np.uint8)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        predict_patches(model, image, patch=tile, input_size=input_size, device=device)
    if cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n):
        predict_patches(model, image, patch=tile, input_size=input_size, device=device)
    if cuda:
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    out = {"fps": n / dt, "device": torch.cuda.get_device_name(device) if cuda else str(device)}
    out["peak_gpu_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3 if cuda else None
    return out
