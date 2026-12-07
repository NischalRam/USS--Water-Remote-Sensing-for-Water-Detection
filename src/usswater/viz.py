"""Plotting helpers for the notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

WATER_RGB = np.array([30, 144, 255], dtype=np.float32)  # dodger blue
MISS_RGB = np.array([255, 165, 0], dtype=np.float32)  # orange: water the model missed
FALSE_RGB = np.array([220, 20, 60], dtype=np.float32)  # crimson: predicted water that is not


def overlay(image: np.ndarray, mask: np.ndarray, color=WATER_RGB, alpha: float = 0.45) -> np.ndarray:
    out = image.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.asarray(color, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def error_map(image: np.ndarray, pred: np.ndarray, target: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Correct water in blue, missed water in orange, false water in red."""
    p, t = pred.astype(bool), target.astype(bool)
    out = overlay(image, p & t, WATER_RGB, alpha)
    out = overlay(out, ~p & t, MISS_RGB, alpha)
    return overlay(out, p & ~t, FALSE_RGB, alpha)


def show_row(panels: list[tuple[str, np.ndarray]], size: float = 4.0, suptitle: str | None = None):
    fig, axes = plt.subplots(1, len(panels), figsize=(size * len(panels), size))
    for ax, (title, img) in zip(np.atleast_1d(axes), panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1 if img.ndim == 2 else None)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig
