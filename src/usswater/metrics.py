"""Binary water / non-water segmentation metrics.

Two ways of averaging are reported, because they give different numbers:

* ``micro_*`` - pool every test pixel into one confusion matrix, then compute the metric.
  For a single confusion matrix, F1 = 2 * IoU / (1 + IoU) always holds.
* ``macro_*`` - compute the metric per tile, then average the tiles.

``miou_2class`` is the mean of the water IoU and the non-water IoU (micro), another common
definition of "IoU" in segmentation papers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


def _safe(num: float, den: float, empty: float = 1.0) -> float:
    return float(num / den) if den > 0 else empty


def scores(tp: float, fp: float, fn: float, tn: float) -> dict[str, float]:
    return {
        "iou": _safe(tp, tp + fp + fn),
        "precision": _safe(tp, tp + fp),
        "recall": _safe(tp, tp + fn),
        "f1": _safe(2 * tp, 2 * tp + fp + fn),
        "iou_background": _safe(tn, tn + fp + fn),
        "accuracy": _safe(tp + tn, tp + tn + fp + fn),
    }


@dataclass
class MetricAccumulator:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    per_tile: list[dict] = field(default_factory=list)

    def update(self, pred, target, name: str | None = None, **extra) -> dict:
        """Add one tile. ``pred`` and ``target`` are boolean/0-1 arrays or tensors of equal shape."""
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        p, t = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
        tp = int(np.count_nonzero(p & t))
        fp = int(np.count_nonzero(p & ~t))
        fn = int(np.count_nonzero(~p & t))
        tn = int(p.size - tp - fp - fn)
        self.tp, self.fp, self.fn, self.tn = self.tp + tp, self.fp + fp, self.fn + fn, self.tn + tn
        row = {"name": name, **extra, "tp": tp, "fp": fp, "fn": fn, "tn": tn, **scores(tp, fp, fn, tn)}
        self.per_tile.append(row)
        return row

    def compute(self) -> dict[str, float]:
        micro = scores(self.tp, self.fp, self.fn, self.tn)
        out = {f"micro_{k}": v for k, v in micro.items()}
        out["miou_2class"] = (micro["iou"] + micro["iou_background"]) / 2
        if self.per_tile:
            for k in ("iou", "precision", "recall", "f1"):
                out[f"macro_{k}"] = float(np.mean([r[k] for r in self.per_tile]))
        out["tiles"] = len(self.per_tile)
        return out
