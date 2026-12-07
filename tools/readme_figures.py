"""Charts and tables of the CPU study for the README of the public dataset repository.

    .venv/bin/python tools/readme_figures.py <out_dir>

Writes <out_dir>/iou_by_model_{light,dark}.png and iou_by_category_{light,dark}.png (shown with a
<picture> element so GitHub picks the one for the reader's theme) and prints the markdown tables.
Scores are recomputed from runs/cpu_study/<run>/test_per_tile.csv, without the tiles removed on
2026-12-06, so the site hold-out runs are scored on the 165 test tiles that remain.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RUNS = ROOT / "runs" / "cpu_study"

from usswater.data import parse_tile_name  # noqa: E402
from usswater.metadata import load_removed_tiles  # noqa: E402

MODELS = [  # run on the random split, label, run on the site hold-out (or None)
    ("new_unet_effb0_better", "New approach", "U-Net + EfficientNet-B0", "new_unet_effb0_better_site_holdout"),
    ("paper_segformer_b0", "SegFormer-B0", "", "paper_segformer_b0_site_holdout"),
    ("paper_deeplabv3plus", "DeepLabV3+", "", None),
    ("paper_pspnet", "PSPNet", "", None),
]
CATEGORIES = {"pond": "Pond", "lake": "Lake", "creek": "Creek", "lagoon": "Lagoon",
              "harbor_shipyard": "Harbor / shipyard", "river": "River", "ocean_coastal": "Ocean / coastal"}

# reference palette of the dataviz method, surfaces set to GitHub's page colours
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262c36", axis="#474747",
                 s1="#338ced", s2="#e76624"),
}
FONT = "Noto Sans"
DPI = 100  # sizes below are in screen pixels at this dpi; files are saved at 2x


def pooled(df: pd.DataFrame) -> dict:
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    return dict(IoU=100 * tp / (tp + fp + fn), F1=100 * 2 * tp / (2 * tp + fp + fn),
                precision=100 * tp / (tp + fp), recall=100 * tp / (tp + fn), tiles=len(df))


def per_tile(run: str) -> pd.DataFrame:
    removed = set(load_removed_tiles().tile_id)
    df = pd.read_csv(RUNS / run / "test_per_tile.csv", encoding="utf-8")
    return df[~df.name.map(lambda n: parse_tile_name(n).tile_id).isin(removed)]


def collect() -> dict:
    rows = []
    for run, label, sub, site_run in MODELS:
        r = json.loads((RUNS / run / "results.json").read_text())
        tta = json.loads((RUNS / run / "results_tta.json").read_text())
        row = dict(label=label, sub=sub, params_M=r["params_M"], train_h=r["train_minutes"] / 60,
                   tiles_per_s=r["fps"], IoU_TTA=100 * tta["micro_iou"], **pooled(per_tile(run)))
        if site_run:
            st = per_tile(site_run)
            row["site"] = pooled(st)
            row["site_cat"] = {c: pooled(g)["IoU"] for c, g in st.groupby("category")}
            row["site_cat_n"] = st.category.value_counts().to_dict()
            row["site_sites"] = st.site_id.nunique()
        rows.append(row)
    return dict(models=rows)


# ------------------------------------------------------------------ drawing helpers

def _axes(fig, left, top, right, bottom):
    """Axes placed by pixel margins."""
    w, h = fig.get_size_inches() * DPI
    return fig.add_axes([left / w, bottom / h, 1 - (left + right) / w, 1 - (top + bottom) / h])


def _header(fig, t, title, subtitle, legend=()):
    w, h = fig.get_size_inches() * DPI
    fig.text(16 / w, 1 - 24 / h, title, color=t["ink"], fontsize=10.5, fontweight="semibold", family=FONT)
    fig.text(16 / w, 1 - 44 / h, subtitle, color=t["ink2"], fontsize=8.5, family=FONT)
    x = 16
    for color, text in legend:
        fig.patches.append(Rectangle(((x) / w, 1 - 69 / h), 10 / w, 10 / h, transform=fig.transFigure,
                                     facecolor=color, edgecolor="none"))
        lab = fig.text((x + 16) / w, 1 - 69 / h, text, color=t["ink2"], fontsize=8.5, family=FONT)
        fig.canvas.draw()
        x += 16 + lab.get_window_extent().width * DPI / fig.dpi + 22


def _style(ax, t):
    ax.set_facecolor(t["surface"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=t["ink2"], labelsize=8.5)
    for lab in ax.get_xticklabels():
        lab.set_family(FONT)
    ax.grid(axis="x", color=t["grid"], linewidth=0.72)
    ax.set_axisbelow(True)


def _px(ax):
    """Data units per pixel in x and y."""
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return (x1 - x0) / bb.width * ax.figure.dpi / DPI, abs(y1 - y0) / bb.height * ax.figure.dpi / DPI


# ------------------------------------------------------------------ charts

def chart_models(data, t, out):
    ms = data["models"]
    fig = plt.figure(figsize=(7.6, 2.95), dpi=DPI, facecolor=t["surface"])
    _header(fig, t, "Water IoU by model",
            "CPU re-training study, December 2026 · all test pixels pooled · higher is better",
            [(t["s1"], "Random split (149 test tiles)"), (t["s2"], "Held-out sites (165 test tiles)")])
    ax = _axes(fig, 190, 92, 24, 34)
    ax.set_xlim(88.5, 95.0)
    ax.set_ylim(-0.6, len(ms) - 0.4)
    _style(ax, t)
    ax.set_xticks(range(89, 96))
    ax.set_xticklabels([f"{v}%" for v in range(89, 96)])
    ax.set_yticks([])
    fig.canvas.draw()
    _, ypp = _px(ax)
    for i, m in enumerate(ms):
        y = len(ms) - 1 - i
        ax.text(-0.02, y + (0.1 if m["sub"] else 0), m["label"], transform=ax.get_yaxis_transform(),
                       ha="right", va="center", color=t["ink"], fontsize=9, family=FONT,
                       fontweight="semibold" if m["sub"] else "normal")
        if m["sub"]:
            ax.text(-0.02, y - 0.22, m["sub"], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    color=t["ink2"], fontsize=8, family=FONT)
        pts = [(m["IoU"], t["s1"])]
        if "site" in m:
            pts.append((m["site"]["IoU"], t["s2"]))
            ax.plot([m["site"]["IoU"], m["IoU"]], [y, y], color=t["axis"], linewidth=1.44, zorder=2,
                    solid_capstyle="round")
        for v, c in pts:
            ax.plot([v], [y], "o", markersize=7.2, markerfacecolor=c, markeredgecolor=t["surface"],
                    markeredgewidth=1.44, zorder=3)
            ax.text(v, y + 13 * ypp, f"{v:.1f}", ha="center", va="bottom", color=t["ink"], fontsize=8.5,
                    family=FONT)
    fig.savefig(out, dpi=2 * DPI, facecolor=t["surface"])
    plt.close(fig)


def chart_categories(data, t, out):
    m = data["models"][0]
    cats = sorted(m["site_cat"], key=lambda c: -m["site_cat"][c])
    pitch, bar = 30, 18  # pixels
    top, bottom = 64, 34
    fig = plt.figure(figsize=(7.6, (top + bottom + pitch * len(cats)) / DPI), dpi=DPI, facecolor=t["surface"])
    _header(fig, t, "Water IoU by scene category, on sites never seen in training",
            f"New approach · {m['site']['tiles']} test tiles from {m['site_sites']} held-out sites · "
            "higher is better")
    ax = _axes(fig, 190, top, 56, bottom)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(cats) - 0.5, -0.5)
    _style(ax, t)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_yticks([])
    ax.axvline(0, color=t["axis"], linewidth=0.72, zorder=1)
    fig.canvas.draw()
    xpp, ypp = _px(ax)
    h = bar * ypp
    for i, c in enumerate(cats):
        v = m["site_cat"][c]
        r = 4 * xpp
        ax.add_patch(FancyBboxPatch((0, i - h / 2), v, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    mutation_aspect=ypp / xpp, facecolor=t["s1"], edgecolor="none", zorder=2))
        ax.add_patch(Rectangle((0, i - h / 2), v / 2, h, facecolor=t["s1"], edgecolor="none", zorder=2))
        ax.text(v + 6 * xpp, i, f"{v:.1f}", va="center", ha="left", color=t["ink"], fontsize=8.5, family=FONT)
        ax.text(-0.02, i, CATEGORIES[c], transform=ax.get_yaxis_transform(), ha="right", va="center",
                color=t["ink"], fontsize=9, family=FONT)
    fig.savefig(out, dpi=2 * DPI, facecolor=t["surface"])
    plt.close(fig)


# ------------------------------------------------------------------ tables

def tables(data) -> str:
    ms = data["models"]
    out = ["| model | parameters | IoU (%) | F1 (%) | precision (%) | recall (%) | IoU with flips (%) |"
           " CPU training time | CPU speed (tiles/s) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ms:
        name = f"**{m['label']}** ({m['sub']})" if m["sub"] else m["label"]
        out.append(f"| {name} | {m['params_M']:.1f} M | {m['IoU']:.1f} | {m['F1']:.1f} | {m['precision']:.1f} | "
                   f"{m['recall']:.1f} | {m['IoU_TTA']:.1f} | {m['train_h']:.1f} h | {m['tiles_per_s']:.1f} |")
    out += ["", "| model | IoU (%) | F1 (%) | precision (%) | recall (%) |", "|---|---:|---:|---:|---:|"]
    for m in ms:
        if "site" in m:
            s = m["site"]
            name = f"**{m['label']}** ({m['sub']})" if m["sub"] else m["label"]
            out.append(f"| {name} | {s['IoU']:.1f} | {s['F1']:.1f} | {s['precision']:.1f} | {s['recall']:.1f} |")
    a, b = [m for m in ms if "site" in m]
    out += ["", f"| category | test tiles | {a['label']} | {b['label']} |", "|---|---:|---:|---:|"]
    for c in sorted(a["site_cat"], key=lambda c: -a["site_cat"][c]):
        out.append(f"| {CATEGORIES[c]} | {a['site_cat_n'][c]} | {a['site_cat'][c]:.1f} | {b['site_cat'][c]:.1f} |")
    return "\n".join(out)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = collect()
    for mode, t in THEMES.items():
        chart_models(data, t, out / f"iou_by_model_{mode}.png")
        chart_categories(data, t, out / f"iou_by_category_{mode}.png")
    print(tables(data))


if __name__ == "__main__":
    main(sys.argv[1])
