"""Generate the notebooks in ../notebooks from the cell definitions below.

    python tools/build_notebooks.py

Edit the cells here (not in the .ipynb files) so all notebooks share the same setup code.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

OUT = Path(__file__).resolve().parent.parent / "notebooks"

CITATION = (
    "Vooda, N., Uddin, M.S., Ambati, M.G.R., Shaikh, A.R., Karasani, M.S.L., Hughes, M.C. and Vaezi, M. (2026). "
    "A novel high-resolution satellite imagery approach for surface water detection in the United States. "
    "*Hydrological Sciences Journal*. https://doi.org/10.1080/02626667.2026.2729470"
)
NOTICE = (
    "> **Imagery notice.** USS-Water tiles are Google Earth imagery (© Google and its imagery providers). "
    "The authors do not relicense this imagery: use it for research, keep the attribution, and do not "
    "redistribute it outside Google's terms. Masks and metadata: CC BY 4.0; code and trained weights: MIT."
)

SETUP = r'''
# Setup: works on Google Colab, Kaggle or your own computer.
# (On Kaggle, turn on "Internet" in the notebook settings; for training also pick a GPU accelerator.)
import os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection"
QUICK = os.environ.get("USSWATER_QUICK") == "1"  # tiny settings, used only for automated tests
RUNS = Path(os.environ.get("USSWATER_RUNS", "runs"))

# The repository holds both the code and the dataset. Use it if this notebook runs inside a copy,
# otherwise download it (about 1 GB, a few minutes). On Kaggle it goes to /kaggle/temp, because everything
# in /kaggle/working is saved with the notebook.
CLONE = Path("/kaggle/temp/uss-water") if Path("/kaggle").is_dir() else Path("uss-water").resolve()
REPO = next((p for p in [Path.cwd(), *Path.cwd().parents, CLONE] if (p / "src" / "usswater").is_dir()), None)
if REPO is None:
    CLONE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(CLONE)], check=True)
    REPO = CLONE
try:
    import usswater
except ImportError:  # install the package and the libraries it needs
    %pip install -q -e "{REPO}"
    sys.path.insert(0, str(REPO / "src"))
    import usswater
print("usswater", usswater.__version__, "| repository:", REPO)
'''

DATA = r'''
# Find the dataset: the images/ and masks/ folders of the repository, or an earlier download.
from usswater.download import download, find_data_root, fix_filenames

if os.environ.get("USSWATER_DATA"):
    DATA_ROOT = Path(os.environ["USSWATER_DATA"])
else:
    DATA_ROOT = find_data_root([REPO]) or find_data_root()
if DATA_ROOT is None:
    DATA_ROOT = download("data/uss-water")
else:
    fix_filenames(DATA_ROOT)  # only changes an older copy: gives 99 tiles their corrected 2024 names
print("Data folder:", DATA_ROOT, "|", len(list((DATA_ROOT / "images").iterdir())), "images")
'''

LOAD_MODEL = r'''
# Load trained weights: a published model by name (downloaded once, then cached), or your own checkpoint.
from usswater.predict import PRETRAINED, load_model

WEIGHTS = os.environ.get("USSWATER_CHECKPOINT") or "new_unet_effb0_better"  # or e.g. "runs/unetplus/last.pt"
model, cfg = load_model(WEIGHTS)
device = next(model.parameters()).device
print("weights:", WEIGHTS, "| model:", cfg["model"], "| trained on split:", cfg.get("split"), "| device:", device)
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(dedent(s).strip())


def code(s: str):
    return nbf.v4.new_code_cell(dedent(s).strip())


def header(title: str, intro: str) -> list:
    return [md(f"# {title}\n\n{dedent(intro).strip()}\n\n**Paper:** {CITATION}\n\n{NOTICE}")]


# ------------------------------------------------------------------ 01 explore
NB01 = header(
    "01 · Explore the USS-Water dataset",
    """
    USS-Water has **1,481 RGB tiles** (1000 × 1000 px, 0.3 m per pixel) from **146 sites** across the
    United States, each with a hand-checked binary **water / non-water mask**. Tiles are grouped into seven
    scene categories (creek, harbor/shipyard, lagoon, lake, ocean/coastal, pond, river); the categories
    describe the scene, while the model predicts water vs. non-water only.

    This notebook shows what is in the dataset, where it comes from, and how the train/test splits work.
    """,
) + [
    code(SETUP),
    code(DATA),
    md("## 1. The metadata table\n\nOne row per tile: location, state, category, site, and how much of the tile is water."),
    code("""
    import pandas as pd
    from usswater.metadata import load_metadata, summarize

    meta = load_metadata()
    meta.head()
    """),
    md("""
    Per-category summary. `water_pixel_share_%` is the share of labelled pixels that are water; the paper
    reports tile counts only (its limitation 8), so this column is new.
    """),
    code("summarize(meta)"),
    md("## 2. Where the tiles come from"),
    code("""
    sites = (meta.groupby(["site_id", "category", "state"])
                 .agg(lat=("lat", "first"), lon=("lon", "first"), tiles=("filename", "size"))
                 .reset_index())
    try:
        import plotly.express as px
        fig = px.scatter_geo(sites, lat="lat", lon="lon", color="category", size="tiles", hover_name="state",
                             scope="usa", title="USS-Water sites (marker size = number of tiles)")
        fig.show()
    except ImportError:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 6))
        for cat, g in sites.groupby("category"):
            ax.scatter(g.lon, g.lat, s=10 + 2 * g.tiles, label=cat, alpha=0.7)
        ax.set(xlabel="longitude", ylabel="latitude", title="USS-Water sites (marker size = number of tiles)")
        ax.legend(fontsize=8)
        plt.show()
    """),
    code("""
    import matplotlib.pyplot as plt

    counts = meta.groupby(["state", "category"]).size().unstack(fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    counts.plot.barh(stacked=True, figsize=(9, 11), width=0.8, title="Tiles per state and category")
    plt.xlabel("tiles"); plt.ylabel(""); plt.tight_layout(); plt.show()
    """),
    code("""
    order = meta.groupby("category")["water_fraction"].median().sort_values().index
    ax = meta.boxplot(column="water_fraction", by="category", positions=range(len(order)), figsize=(9, 4))
    ax.set_xticks(range(1, len(order) + 1), order, rotation=20)
    plt.suptitle(""); plt.title("Share of each tile that is water, by category"); plt.ylabel("water fraction")
    plt.tight_layout(); plt.show()
    """),
    md("## 3. Look at some tiles\n\nOne tile per category: the image, then the image with the water mask in blue."),
    code("""
    from usswater.data import read_image, read_mask, find_mask
    from usswater.viz import overlay

    have = {p.name for p in (DATA_ROOT / "images").iterdir()}
    examples = meta[meta.filename.isin(have)].groupby("category").head(1)
    fig, axes = plt.subplots(2, len(examples), figsize=(3 * len(examples), 6.2), squeeze=False)
    for i, row in enumerate(examples.itertuples()):
        img = read_image(DATA_ROOT / "images" / row.filename)
        msk = read_mask(find_mask(DATA_ROOT / "masks", row.filename))
        axes[0, i].imshow(img); axes[0, i].set_title(f"{row.category}\\n{row.state}", fontsize=9)
        axes[1, i].imshow(overlay(img, msk)); axes[1, i].set_title(f"water {100*row.water_fraction:.0f}%", fontsize=9)
        for ax in axes[:, i]: ax.axis("off")
    plt.tight_layout(); plt.show()
    """),
    md("""
    ## 4. Data-quality notes

    Found while building this release; worth knowing before you train:

    * **99 file names were corrected.** The `fix` column says why, and `original_filename` keeps the 2024 name.
      * 74 tiles had a state that does not match their coordinates (checked against official US Census Bureau
        boundaries): the 22 "Mississippi" lagoons are in Chicago, Illinois; the 51 "New Mexico" harbors are in
        Baldwin County, Alabama; one "Virginia" creek is in North Carolina.
      * 25 names had a hidden non-breaking space before `Washington`.

      `usswater download` applies these renames by itself. With them the dataset covers **41 states** (the paper
      says 44; its Table 2 lists 42).
    * Unique coordinates give **146 sites** (the paper says 147).
    * Two tiles were removed (the paper has 1,483): their masks were empty although the image shows water
      (`src/usswater/resources/removed_tiles.csv`).
    * Six tiles are not exactly 1000 × 1000 px, and two masks contain no water because the image has none.
      These are kept as they are and listed in the `issues` column.

    Notebook **06** shows every one of these tiles, and `reports/data_issues.csv` lists them.
    """),
    code("""
    fixed = meta[meta.fix.fillna("") != ""]
    print(len(fixed), "tiles renamed")
    display(fixed.groupby("fix").size().rename("tiles").reset_index())
    issues = meta[meta.issues.fillna("") != ""]
    display(issues[["filename", "category", "height", "width", "water_fraction", "issues"]])
    """),
    md("""
    ## 5. Train/test splits

    * **`random_image_v1`**: the paper's protocol, a random 90/10 split of tiles (stratified by category).
      The paper's original split list was not kept, so this is a new fixed split; scores are close to,
      but not identical with, the paper's.
    * **`site_holdout_v1`**: every tile from a site goes to the same side. Neighbouring tiles from one site look
      alike, so the random split lets the model see "almost the same" places in training. This split measures
      how well a model handles places it has never seen, which is the honest number for real use.
      Some categories come from very few sites (ocean/coastal: 3, river: 5), so their test share is larger.
    """),
    code("""
    from usswater.splits import describe, load_split

    for name in ["random_image_v1", "site_holdout_v1"]:
        print(name); display(describe(load_split(name)))
    meta.groupby("category").site_id.nunique().rename("sites per category").to_frame().T
    """),
]

# ------------------------------------------------------------------ 00 start here
NB00 = header(
    "00 · Start here: find water in satellite images, step by step",
    """
    This notebook walks through the whole workflow. Run the cells from top to bottom; each step explains what it
    does. No GPU is needed: everything runs on a normal CPU in about 10 minutes.

    | step | what happens |
    |---|---|
    | 1 | get the code and the dataset |
    | 2 | find the dataset folders |
    | 3 | look at a tile and its water mask |
    | 4 | choose a trained model |
    | 5 | let the model find water in test tiles |
    | 6 | score the model on its whole test set |
    | 7 | use the model on your own image |

    **Open it in:** [Google Colab](https://colab.research.google.com/github/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/blob/main/notebooks/00_start_here.ipynb)
    (Runtime → Run all), [Kaggle](https://www.kaggle.com/code/nischalvooda/uss-water-surface-water-detection-step-by-step) (Copy & Edit; the published version shows every result), or Jupyter
    on your own computer.
    """,
) + [
    md("""
    ## Step 1 · Get the code and the dataset

    Everything is in one GitHub repository:

    ```
    images/          1,481 satellite image tiles (JPG, 1000 x 1000 pixels, 0.3 m per pixel)
    masks/           1,481 water masks, one per image (1 = water, 0 = not water)
    src/usswater/    the Python package: data loading, models, training, prediction
    notebooks/       this notebook and the others
    results/         logs, scores and settings of every model we trained
    ```

    The next cell checks whether this notebook runs inside a copy of the repository. If not (Colab, Kaggle), it
    downloads it with `git clone` (about 1 GB) and installs the package with `pip`. On your own computer you can do
    the same in a terminal and then open this notebook from the `notebooks/` folder:

    ```bash
    git clone https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection.git
    cd USS--Water-Remote-Sensing-for-Water-Detection
    pip install -e ".[notebooks]"
    ```
    """),
    code(SETUP),
    md("""
    ## Step 2 · Find the dataset

    The images are in `images/` and the masks in `masks/`. A file name holds the tile's metadata:

    ```
    images/<latitude>,<longitude>_<State>_<Category>_<ID>.jpg
    masks/<latitude>,<longitude>_<State>_<Category>_<ID>_mask.jpg
    ```

    If you downloaded the dataset earlier (before December 2026), the next cell also brings its file names up to
    date.
    """),
    code(DATA),
    md("""
    ## Step 3 · Look at a tile and its water mask

    `load_metadata()` returns one row per tile (location, state, category, share of water). `read_image` and
    `read_mask` load the files as arrays. The mask is 1 where a person marked water.
    (Images: Google Earth imagery, © Google and its imagery providers.)
    """),
    code("""
    import matplotlib.pyplot as plt
    from usswater.data import find_mask, read_image, read_mask
    from usswater.metadata import load_metadata
    from usswater.viz import overlay, show_row

    meta = load_metadata()
    print(len(meta), "tiles,", meta.site_id.nunique(), "sites,", meta.state.nunique(), "states")
    display(meta.category.value_counts().rename("tiles").to_frame())

    row = meta[meta.category == "harbor_shipyard"].iloc[0]
    image = read_image(DATA_ROOT / "images" / row.filename)
    mask = read_mask(find_mask(DATA_ROOT / "masks", row.filename))
    print(row.filename, "|", image.shape, "|", f"{100 * mask.mean():.0f}% water")
    show_row([("image", image), ("mask (white = water)", mask), ("water in blue", overlay(image, mask))], size=4)
    plt.show()
    """),
    md("""
    ## Step 4 · Choose a trained model

    We trained 13 models in December 2026 (see notebook **07** for every training curve). Their weights are on the
    repository's [Releases page](https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/releases)
    and download automatically the first time you load them (15 to 107 MB each).

    * **`new_unet_effb0_better`** is the most accurate on the paper's random split and is used below.
    * Names ending in `_site_holdout` were trained without 26 whole sites, so they can be tested on places they
      have never seen.
    * `paper_*` models follow the paper's training settings; `select_*` and `pilot_*` were trained while choosing
      the new approach.

    Change `WEIGHTS` in the next cell to try another model, or give the path of your own checkpoint
    (for example `runs/unetplus/last.pt` from notebook 03).
    """),
    code("""
    import pandas as pd
    from usswater.predict import PRETRAINED

    pd.DataFrame([(name, what) for name, (_, what) in PRETRAINED.items()], columns=["name", "what it is"])
    """),
    code(LOAD_MODEL),
    md("""
    ## Step 5 · Let the model find water in test tiles

    Test tiles were never used in training. `predict_patches` resizes each 1000 x 1000 tile to the model's input
    size, predicts the probability of water for every pixel, and resizes it back; `to_mask` keeps pixels above 0.5.

    Colours in the last panel: **blue** = water found correctly, **orange** = water the model missed,
    **red** = the model said water but there is none. (Images: Google Earth imagery, © Google and its imagery
    providers.)
    """),
    code("""
    from usswater.metrics import MetricAccumulator
    from usswater.predict import predict_patches, to_mask
    from usswater.splits import files_for, keep_available, load_split
    from usswater.viz import error_map

    SPLIT = cfg.get("split") or "random_image_v1"  # test on the split the model was trained for
    test_files = files_for(keep_available(load_split(SPLIT), DATA_ROOT), "test")
    print(len(test_files), "test tiles in", SPLIT)

    for name in test_files[: 2 if QUICK else 4]:
        img = read_image(DATA_ROOT / "images" / name)
        truth = read_mask(find_mask(DATA_ROOT / "masks", name))
        prob = predict_patches(model, img, input_size=cfg["input_size"], normalize=cfg["normalize"])
        pred = to_mask(prob)
        acc = MetricAccumulator(); acc.update(pred, truth)
        show_row([("image", img), ("true water", overlay(img, truth)), ("water probability", prob),
                  ("prediction vs truth", error_map(img, pred, truth))], size=3.4,
                 suptitle=f"{name}   IoU = {100 * acc.compute()['micro_iou']:.1f}%")
        plt.show()
    """),
    md("""
    ## Step 6 · Score the model on its whole test set

    `evaluate` predicts every test tile and counts correct and wrong water pixels. **IoU** (intersection over union)
    is the water both the model and the mask agree on, divided by the water either of them marks; **F1**, precision
    and recall are also shown. With `new_unet_effb0_better` this reproduces the README's 93.6% IoU on the random
    split. It takes about a minute per 150 tiles on a CPU.
    """),
    code("""
    from usswater.evaluate import evaluate

    files = test_files[:4] if QUICK else test_files
    summary, per_tile, per_cat = evaluate(model, DATA_ROOT, files, cfg["input_size"], cfg["normalize"], meta=meta)
    print(f"{len(files)} tiles | IoU {100 * summary['micro_iou']:.1f}% | F1 {100 * summary['micro_f1']:.1f}% | "
          f"precision {100 * summary['micro_precision']:.1f}% | recall {100 * summary['micro_recall']:.1f}%")
    display(per_cat.round(3))
    """),
    md("""
    The worst tiles show where the model struggles (often surf, foam, wet sand and shadows):
    """),
    code("""
    per_tile.sort_values("iou").head(5)[["name", "category", "iou", "precision", "recall"]].round(3)
    """),
    md("""
    ## Step 7 · Use the model on your own image

    Any RGB image works (JPG, PNG or GeoTIFF) at any size: large scenes are split into blocks and blended back
    together. The models learned from 0.3 m Google Earth imagery of the US, so they work best on similar overhead
    images.

    * **Colab:** run `from google.colab import files; files.upload()` and set `MY_IMAGE` to the file name.
    * **Kaggle:** add your image as a dataset ("+ Add Input") and set `MY_IMAGE` to its path under `/kaggle/input/`.
    * **Your computer:** set `MY_IMAGE` to the file's path.
    """),
    code("""
    from usswater.predict import predict_large_scene, save_mask

    MY_IMAGE = None  # e.g. "my_scene.tif"
    if QUICK:
        MY_IMAGE = str(DATA_ROOT / "images" / test_files[0])

    if MY_IMAGE:
        img = read_image(MY_IMAGE)
        prob = predict_large_scene(model, img, input_size=cfg["input_size"], normalize=cfg["normalize"])
        mask = to_mask(prob)
        show_row([("your image", img), ("predicted water", overlay(img, mask))], size=5); plt.show()
        out = Path(MY_IMAGE).stem + "_water.png"
        save_mask(mask, out)
        print(f"{100 * mask.mean():.1f}% water; mask saved to {out}")
    """),
    md("""
    ## Next steps

    | notebook | what it does |
    |---|---|
    | **01** explore the dataset | maps, categories, water share, train/test splits |
    | **03** train U-Net+ | train a model yourself with the paper's settings (GPU recommended) |
    | **04** benchmark models | train and compare all models of the paper |
    | **05** large scenes | water maps for scenes too big for memory, GeoTIFF in and out |
    | **06** data issues | every tile that was renamed, removed or flagged |
    | **07** training logs | loss and validation curves of all 13 models we trained, and their scores |

    The same steps work from the command line: `usswater weights`, `usswater evaluate --checkpoint
    new_unet_effb0_better`, `usswater predict --checkpoint new_unet_effb0_better --input my_scene.tif --output
    my_scene_water.tif`.
    """),
]

# ------------------------------------------------------------------ 03 train
NB03 = header(
    "03 · Train U-Net+ and reproduce the paper",
    """
    Trains **U-Net+** with the paper's settings (Adam, learning rate 1e-4, BCE + Dice loss, 60 epochs,
    batch size 8, 512 × 512 input, flips / rotation / brightness augmentation), then scores it on the
    test tiles at full resolution and compares the numbers with Table 4 of the paper.

    **Needs a GPU** (Kaggle or Colab free tier is enough). Expect roughly 1–3 hours for 60 epochs on a free GPU;
    this has not been timed yet.

    U-Net+ here is a **reimplementation from the paper's description** (the original training code was not kept),
    and the test split is new, so expect numbers close to, but not exactly, the paper's.
    """,
) + [
    code(SETUP),
    code(DATA),
    code("""
    import torch
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none - training on CPU will be very slow")
    """),
    md("## 1. Settings\n\nChange `split` to `\"site_holdout_v1\"` to test on places the model has never seen."),
    code("""
    from usswater.splits import describe, keep_available, load_split
    from usswater.train import TrainConfig, train

    cfg = TrainConfig(
        model="unetplus",
        split="random_image_v1",
        data_root=str(DATA_ROOT),
        out_dir=str(RUNS / "unetplus"),
        epochs=60, batch_size=8, lr=1e-4, input_size=512,
    )
    if QUICK:
        cfg.epochs, cfg.batch_size, cfg.input_size, cfg.workers, cfg.pretrained, cfg.limit = 1, 4, 128, 0, False, 16

    split = keep_available(load_split(cfg.split), DATA_ROOT)
    describe(split)
    """),
    md("## 2. Train\n\nProgress prints once per epoch. The final model is saved to `runs/unetplus/last.pt`."),
    code("results = train(cfg, split=split)"),
    md("""
    ## 3. Compare with the paper

    **About the metrics.** "micro" pools all test pixels into one count; "macro" averages per tile.
    For one pooled count, F1 = 2·IoU / (1 + IoU) always holds. The paper's Table 4 values do not satisfy this
    (for example, IoU 83.2% would mean F1 ≈ 90.8%, not 93.6%), so the paper's IoU was probably averaged
    differently. That is why both versions are shown here.
    """),
    code("""
    import pandas as pd
    from usswater.models import PAPER_TABLE4

    p, r = PAPER_TABLE4["unetplus"], results
    pd.DataFrame(
        {"paper (Table 4)": [p["iou"], None, p["f1"], None, 100 * p["precision"], 100 * p["recall"], p["fps"], p["gpu_gb"]],
         "this run": [100 * r["micro_iou"], 100 * r["macro_iou"], 100 * r["micro_f1"], 100 * r["macro_f1"],
                      100 * r["micro_precision"], 100 * r["micro_recall"], r["fps"], r["peak_gpu_gb"]]},
        index=["IoU % (micro)", "IoU % (macro)", "F1 % (micro)", "F1 % (macro)", "precision %", "recall %",
               "tiles / second", "peak GPU memory (GB)"],
    ).round(2)
    """),
    code("""
    import matplotlib.pyplot as plt

    hist = pd.read_csv(Path(cfg.out_dir) / "history.csv")
    hist.plot(x="epoch", y="train_loss", marker="o", figsize=(7, 3), title="Training loss"); plt.show()
    per_cat = Path(cfg.out_dir) / "test_per_category.csv"
    if per_cat.exists():
        display((pd.read_csv(per_cat, index_col=0) * [1, 100, 100, 100, 100]).round(1))
    """),
    md("""
    ## 4. Next steps

    * Run again with `split="site_holdout_v1"` (and a new `out_dir`) for the unseen-places score.
    * Use the trained model in notebooks **00** (set `WEIGHTS` to `runs/unetplus/last.pt`) and **05** (large scenes).
    * Compare with the other models in notebook **04**.
    """),
]

# ------------------------------------------------------------------ 04 benchmark
NB04 = header(
    "04 · Benchmark all models (Table 4)",
    """
    Trains the paper's comparison models with identical settings and builds a Table-4-style comparison:
    U-Net+, vanilla U-Net, DeepLabV3+ (ResNet-50), PSPNet (ResNet-50), SegFormer-B0, and an MSResNet-34-style
    network (an approximation: the original MSResNet code is not public).

    Each model takes about as long as notebook 03, so run a few models per session. Results are saved in
    `runs/<model>/results.json`; models that already have results are skipped, and the table uses whatever exists.
    """,
) + [
    code(SETUP),
    code(DATA),
    code("""
    from usswater.models import MODEL_NAMES, PAPER_TABLE4
    from usswater.splits import keep_available, load_split
    from usswater.train import TrainConfig, train

    SPLIT = "random_image_v1"            # or "site_holdout_v1"
    TO_RUN = list(MODEL_NAMES)          # e.g. ["deeplabv3plus", "pspnet"] for one session
    if QUICK:
        TO_RUN = ["unetplus", "segformer_b0"]

    split = keep_available(load_split(SPLIT), DATA_ROOT)
    for name in TO_RUN:
        out = RUNS / SPLIT / name
        if (out / "results.json").exists():
            print("skip (done):", name); continue
        cfg = TrainConfig(model=name, split=SPLIT, data_root=str(DATA_ROOT), out_dir=str(out))
        if QUICK:
            cfg.epochs, cfg.batch_size, cfg.input_size, cfg.workers, cfg.pretrained, cfg.limit = 1, 4, 128, 0, False, 16
        train(cfg, split=split)
    """),
    code("""
    import json
    import pandas as pd

    rows = []
    for f in sorted((RUNS / SPLIT).glob("*/results.json")):
        r = json.loads(f.read_text())
        p = PAPER_TABLE4.get(r["model"], {})
        rows.append({"model": r["model"], "params (M)": r["params_M"],
                     "IoU %": 100 * r["micro_iou"], "F1 %": 100 * r["micro_f1"],
                     "precision": r["micro_precision"], "recall": r["micro_recall"],
                     "tiles/s": r["fps"], "GPU GB": r["peak_gpu_gb"],
                     "paper IoU %": p.get("iou"), "paper F1 %": p.get("f1")})
    table = pd.DataFrame(rows).set_index("model").sort_values("IoU %", ascending=False)
    table.round(3)
    """),
    code("""
    import matplotlib.pyplot as plt

    if len(table):
        fig, ax = plt.subplots(figsize=(7, 4))
        size = 40 + 60 * pd.to_numeric(table["GPU GB"], errors="coerce").fillna(1.0)  # no GPU -> fixed size
        ax.scatter(table["tiles/s"], table["IoU %"], s=size, alpha=0.6)
        for name, r in table.iterrows():
            ax.annotate(name, (r["tiles/s"], r["IoU %"]), fontsize=9, xytext=(5, 3), textcoords="offset points")
        ax.set(xlabel="tiles per second (higher is faster)", ylabel="IoU % (micro)",
               title="Accuracy vs speed (marker size = GPU memory)")
        plt.show()
    """),
]

# ------------------------------------------------------------------ 05 large scene
NB05 = header(
    "05 · Large scenes: tiling and blending",
    """
    Very large scenes do not fit in GPU memory. Following the paper's case studies (Chicago and Gary), the scene
    is split into 2000 × 2000 px blocks that overlap by at least 64 px; each block is predicted with the
    1000 px → 512 px patch pipeline, and the overlaps are alpha-blended so there are no seams.

    Bring your own GeoTIFF (the output keeps its georeferencing), or run the demo below, which builds a
    **synthetic** scene by placing test tiles side by side (it is not a real place; it only shows the mechanics).
    """,
) + [
    code(SETUP),
    code(DATA),
    code(LOAD_MODEL),
    code("""
    import numpy as np
    from usswater.data import find_mask, read_image, read_mask
    from usswater.splits import files_for, keep_available, load_split

    SCENE = None  # e.g. "/kaggle/input/my-scene/chicago.tif"

    if SCENE:
        scene, truth = read_image(SCENE), None
    else:
        from usswater.metadata import load_metadata

        meta = load_metadata()
        full = set(meta.loc[(meta.height == 1000) & (meta.width == 1000), "filename"])
        split = keep_available(load_split("random_image_v1"), DATA_ROOT)
        names = files_for(split, "test") + (files_for(split, "train") if QUICK else [])
        names = [n for n in names if n in full]
        rows, cols = 3, 3 if QUICK else 4
        rows = max(1, min(rows, len(names) // cols))
        names = names[: rows * cols]
        tiles = [read_image(DATA_ROOT / "images" / n) for n in names]
        masks = [read_mask(find_mask(DATA_ROOT / "masks", n)) for n in names]
        scene = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        truth = np.vstack([np.hstack(masks[r * cols:(r + 1) * cols]) for r in range(rows)])
    print("scene size:", scene.shape)
    """),
    code("""
    import time
    from usswater.predict import predict_large_scene, to_mask

    t0 = time.time()
    prob = predict_large_scene(model, scene, block=2000, overlap=64,
                               input_size=cfg["input_size"], normalize=cfg["normalize"])
    mask = to_mask(prob)
    print(f"done in {time.time() - t0:.1f}s; {100 * mask.mean():.1f}% water")
    """),
    code("""
    import matplotlib.pyplot as plt
    from usswater.metrics import MetricAccumulator
    from usswater.viz import overlay

    step = max(1, max(scene.shape[:2]) // 2000)  # downsample for display only
    panels = [("scene", scene[::step, ::step]), ("predicted water", overlay(scene[::step, ::step], mask[::step, ::step]))]
    if truth is not None:
        acc = MetricAccumulator(); acc.update(mask, truth)
        s = acc.compute()
        print(f"IoU {100*s['micro_iou']:.1f}%  F1 {100*s['micro_f1']:.1f}%")
        panels.append(("true water", overlay(scene[::step, ::step], truth[::step, ::step])))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im); ax.set_title(t); ax.axis("off")
    plt.tight_layout(); plt.show()
    """),
    md("## Save the mask\n\nA `.tif` output copies the georeferencing of a GeoTIFF input (needs `pip install rasterio`)."),
    code("""
    from usswater.predict import save_mask

    if SCENE and SCENE.lower().endswith((".tif", ".tiff")):
        save_mask(mask, Path(SCENE).stem + "_water.tif", reference=SCENE)
    else:
        save_mask(mask, "scene_water.png")
    print("saved")
    """),
]


# ------------------------------------------------------------------ 06 review data issues
NB06 = header(
    "06 · Review the corrected and flagged tiles",
    """
    Every tile that was renamed or still has a known problem, shown side by side: **original image | mask
    (white = water) | overlay**, with the file name above each row (and the old name for renamed tiles).
    The same list is in `reports/data_issues.csv`.

    | problem | tiles | status |
    |---|---:|---|
    | wrong state label | 74 | **fixed**: renamed to the state at the tile's coordinates (official US Census Bureau boundaries) |
    | hidden space in file name | 25 | **fixed**: the hidden non-breaking space before `Washington` was removed |
    | mask has no water | 4 | 2 are correct and kept; **2 missed visible water and were removed** |
    | not 1000 × 1000 | 6 | kept: slightly smaller tiles; image and mask sizes match |

    Every remaining image and mask is byte for byte the 2024 file. The renames are listed in
    `src/usswater/resources/filename_fixes.csv` and the 2 removed tiles in `removed_tiles.csv`;
    `usswater download` applies both, and so does `usswater fix-names` for a copy downloaded earlier.
    """,
) + [
    code(SETUP),
    code(DATA),
    code("""
    %config InlineBackend.figure_format = "jpeg"
    import matplotlib.pyplot as plt
    import pandas as pd
    from usswater.data import find_mask, read_image, read_mask
    from usswater.metadata import issues_report, load_metadata
    from usswater.viz import overlay

    meta = load_metadata().fillna({"issues": "", "fix": "", "county": ""})
    have = {p.name for p in (DATA_ROOT / "images").iterdir()}
    report = issues_report(meta)  # the same table as reports/data_issues.csv
    listed = meta[meta.filename.isin(report.filename)]
    print(f"{len(listed)} tiles listed, {listed.filename.isin(have).sum()} of them in {DATA_ROOT}")

    def show_tiles(rows, max_tiles=None, thumb=400):
        rows = rows[rows.filename.isin(have)]
        for r in list(rows.itertuples())[:max_tiles]:
            img = read_image(DATA_ROOT / "images" / r.filename)
            msk = read_mask(find_mask(DATA_ROOT / "masks", r.filename))
            step = max(1, max(img.shape[:2]) // thumb)  # smaller copy for display only
            img, msk = img[::step, ::step], msk[::step, ::step]
            fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
            for ax, (t, im) in zip(axes, [("original", img), ("mask (white = water)", msk), ("overlay", overlay(img, msk))]):
                ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1 if im.ndim == 2 else None)
                ax.set_title(t, fontsize=9); ax.axis("off")
            title = r.filename
            if r.original_filename != r.filename:
                title += f"\\n(was {r.original_filename.replace(chr(160), '<NBSP>')})"
            fig.suptitle(title + "\\n" + "; ".join(filter(None, [r.fix, r.issues])), fontsize=9)
            fig.tight_layout(); plt.show(); plt.close(fig)

    report.groupby(["problem", "status"], sort=False).size().rename("tiles").to_frame()
    """),
    md("""
    ## 1. Wrong state labels: fixed (74 tiles, 10 sites)

    The coordinates in each file name were checked against official US Census Bureau state boundaries
    (`src/usswater/resources/sites.csv`). Every other site (136 of 146) matches its label. These tiles now carry
    the official state in their file name.
    """),
    code("""
    wrong = meta[meta.fix.str.startswith("state label")].sort_values(["site_id", "tile_id"])
    (wrong.assign(old=wrong.fix.str.extract(r": (.+) ->")[0])
          .groupby(["site_id", "old", "state", "county", "category"])
          .agg(tiles=("filename", "size"), lat=("lat", "first"), lon=("lon", "first"))
          .reset_index().rename(columns={"old": "old label", "state": "new label (official state)"}))
    """),
    code("show_tiles(wrong, max_tiles=6 if QUICK else None)"),
    md("""
    ## 2. Hidden space in the file name: fixed (25 tiles)

    The images were fine; the old names had a hidden non-breaking space before `Washington`, which breaks some
    tools (zip programs, for example, stored these names differently).
    """),
    code("""
    hidden = meta[meta.fix.str.startswith("hidden")]
    pd.DataFrame({"old file name (hidden character shown as <NBSP>)": hidden.original_filename.str.replace(chr(160), "<NBSP>"),
                  "new file name": hidden.filename}).reset_index(drop=True)
    """),
    md("""
    ## 3. Masks with no water (4 tiles): 2 kept, 2 removed

    Reviewed by eye. The two shown below are correct: the images have no water (a land crop from a water site).
    **Two were removed from the dataset** in December 2026, because the water is visible but the mask is empty:

    * `Utah_River_1336`: a shallow, green river channel on the left
    * `Florida_Creek_1410`: a dark creek along the right edge and open water along the lower-left edge
    """),
    code("""
    from usswater.metadata import load_removed_tiles
    load_removed_tiles()[["filename", "category", "state", "reason"]]
    """),
    code("""
    no_water = meta[meta.water_pixels == 0]
    display(no_water[["filename", "category", "state", "issues"]])
    show_tiles(no_water)
    """),
    md("## 4. Tiles that are not 1000 × 1000: kept (6 tiles)\n\nImage and mask sizes match each other, so these are usable as they are."),
    code("""
    odd = meta[(meta.height != 1000) | (meta.width != 1000)]
    display(odd[["filename", "category", "height", "width"]])
    show_tiles(odd)
    """),
]


# ------------------------------------------------------------------ 07 training logs
NB07 = header(
    "07 · Training logs of the December 2026 study",
    """
    Every model we trained, epoch by epoch: training loss, learning rate, validation scores, training time and
    final test scores. This notebook needs no dataset and no GPU: it only reads the logs in `results/cpu_study/`
    (from this repository, or from GitHub if you run it elsewhere). It is saved with its outputs, so you can read it
    on GitHub without running it.

    **How the models were trained.** The training code is a reimplementation from the paper (the original was not
    kept), run on a 4-core CPU without a GPU, so each training step saw a random 256 x 256 crop of the 512 x 512
    resized tile instead of the whole tile. Testing always uses whole tiles.

    * `paper_*`: the paper's settings (Adam, learning rate 1e-4, BCE + Dice loss, 60 epochs, batch size 8).
    * `select_*`: 25-epoch runs used to choose the new approach, scored on validation tiles taken from the
      training set (the test tiles were not used to choose). First the training recipe (paper / better / better
      at full resolution), then the encoder.
    * `new_*`: the chosen new approach (U-Net + EfficientNet-B0, AdamW 3e-4, cosine schedule, stronger
      augmentation) trained on all training tiles and tested once.
    * `pilot_*`: a 2-epoch check before the long runs.

    Each run's folder holds `history.csv` (one row per epoch), `results.json` (settings and scores),
    `test_per_tile.csv` and `test_per_category.csv`; `log.txt` is the full study log. The weights of every run are
    on the [Releases page](https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/releases).
    """,
) + [
    code("""
    import json, os, urllib.request
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd

    RAW = "https://raw.githubusercontent.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/main/results/cpu_study"
    LOCAL = next((p / "results" / "cpu_study" for p in [Path.cwd(), *Path.cwd().parents]
                  if (p / "results" / "cpu_study").is_dir()), None)
    BASE = os.environ.get("USSWATER_RESULTS") or (str(LOCAL) if LOCAL else RAW)
    print("reading logs from", "results/cpu_study/ of this repository" if BASE == str(LOCAL) else BASE)

    def read_json(path):
        if BASE.startswith("http"):
            with urllib.request.urlopen(f"{BASE}/{path}") as r:
                return json.load(r)
        return json.loads(Path(BASE, path).read_text())

    # a quiet chart style: thin lines, light grid, one colour per run
    COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.edgecolor": "#c2c2c2",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 1.8,
                         "axes.prop_cycle": plt.cycler(color=COLORS), "legend.frameon": False,
                         "figure.dpi": 110})

    weights = pd.read_csv(f"{BASE}/weights.csv")
    runs, hist = {}, {}
    for name in weights.name:
        runs[name] = read_json(f"{name}/results.json")
        hist[name] = pd.read_csv(f"{BASE}/{name}/history.csv")
    print(len(runs), "runs:", ", ".join(runs))
    """),
    md("## 1. All runs at a glance"),
    code("""
    def recipe(c):
        if c["optimizer"] == "adam" and c["scheduler"] == "none":
            return "paper"
        return "better" + (" (full resolution)" if c["input_size"] == 1000 else "")

    rows = []
    for name, r in runs.items():
        c = r["config"]
        tta = read_json(f"{name}/results_tta.json") if "micro_iou" in r else {}
        rows.append({"run": name, "model": c["model"], "split": c["split"], "recipe": recipe(c),
                     "epochs": c["epochs"], "params (M)": round(r["params_M"], 1),
                     "training (h)": round(r["train_minutes"] / 60, 1),
                     "validation IoU %": round(100 * r["val_iou_last"], 1) if "val_iou_last" in r else None,
                     "test IoU %": round(100 * r["micro_iou"], 1) if "micro_iou" in r else None,
                     "test F1 %": round(100 * r["micro_f1"], 1) if "micro_f1" in r else None,
                     "test IoU with flips %": round(100 * tta["micro_iou"], 1) if tta else None,
                     "test tiles": r.get("tiles")})
    overview = pd.DataFrame(rows).set_index("run")
    overview
    """),
    md("""
    Test scores of the site hold-out runs were computed on 166 tiles; one of them (`Utah_River_1336`) was later
    removed from the dataset, and on the remaining 165 tiles the scores are 90.5% (new approach) and 90.4%
    (SegFormer-B0). The random-split test set (149 tiles) did not change.
    """),
    md("""
    ## 2. Training loss of every run

    One panel per run, one point per epoch. The loss jumps from epoch to epoch because every step sees random
    256 x 256 crops; the trend is what matters.
    """),
    code("""
    names = list(runs)
    cols = 4
    fig, axes = plt.subplots((len(names) + cols - 1) // cols, cols, figsize=(14, 2.6 * ((len(names) + cols - 1) // cols)),
                             sharey=True)
    for ax, name in zip(axes.flat, names):
        h, r = hist[name], runs[name]
        ax.plot(h.epoch, h.train_loss, marker="o", markersize=2.5)
        score = (f"test IoU {100 * r['micro_iou']:.1f}%" if "micro_iou" in r
                 else f"val IoU {100 * r['val_iou_last']:.1f}%")
        ax.set_title(f"{name}\\n{score}", fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel("training loss")
    fig.tight_layout(); plt.show()
    """),
    md("## 3. The paper's settings: four 60-epoch runs\n\nAveraged over 5 epochs to make the trend visible."),
    code("""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for name in ["paper_segformer_b0", "paper_pspnet", "paper_deeplabv3plus", "paper_segformer_b0_site_holdout"]:
        h = hist[name]
        ax.plot(h.epoch, h.train_loss.rolling(5, min_periods=1).mean(), label=name)
    ax.set(xlabel="epoch", ylabel="training loss (5-epoch average)", title="Paper settings: training loss")
    ax.legend(); plt.show()
    """),
    md("""
    ## 4. Choosing the new approach: validation IoU every 5 epochs

    Validation tiles are 10% of the training tiles, held back from training. The score that counted is the last
    one (epoch 25).
    """),
    code("""
    val = pd.DataFrame({n: hist[n].dropna(subset=["val_iou"]).set_index("epoch").val_iou * 100
                        for n in runs if n.startswith("select_")}).round(2)
    display(val)

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    groups = {"Step 1: training recipe (SegFormer-B0)": ["select_segformer_b0_paper", "select_segformer_b0_better",
                                                          "select_segformer_b0_better_native"],
              "Step 2: encoder (better recipe)": ["select_segformer_b0_better", "select_unet_resnet34_better",
                                                  "select_unet_effb0_better", "select_segformer_b2_better"]}
    color_of = {n: COLORS[i] for i, n in enumerate(val.columns)}  # one colour per run in both panels
    for ax, (title, members) in zip(axes, groups.items()):
        for n in members:
            ax.plot(val.index, val[n], marker="o", markersize=4, label=n, color=color_of[n])
        ax.set(title=title, xlabel="epoch")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("validation IoU %")
    fig.tight_layout(); plt.show()
    """),
    md("""
    The better recipe beat the paper recipe at the same resolution, and full 0.3 m resolution did not help in 25
    epochs. Among the encoders, U-Net + EfficientNet-B0 scored highest, so it became the new approach.
    """),
    md("## 5. Learning-rate schedules and training time"),
    code("""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for name in ["paper_segformer_b0", "new_unet_effb0_better"]:
        axes[0].plot(hist[name].epoch, hist[name].lr, label=name)
    axes[0].set(xlabel="epoch", ylabel="learning rate", title="Constant (paper) vs cosine (new approach)")
    axes[0].legend(fontsize=8)

    hours = overview["training (h)"].sort_values()
    axes[1].barh(hours.index, hours.values, height=0.6, color=COLORS[0])
    for y, v in enumerate(hours.values):
        axes[1].text(v + 0.2, y, f"{v:.1f} h", va="center", fontsize=8, color="#191919")
    axes[1].set(xlabel="hours on a 4-core CPU", title="Training time per run")
    axes[1].tick_params(axis="y", labelsize=8); axes[1].grid(axis="y", visible=False)
    fig.tight_layout(); plt.show()
    """),
    md("## 6. Test scores\n\nPooled over all test pixels. \"With flips\" averages the prediction of the tile and its mirror images."),
    code("""
    tested = overview.dropna(subset=["test IoU %"])
    tested[["model", "split", "recipe", "epochs", "params (M)", "training (h)", "test IoU %", "test F1 %",
            "test IoU with flips %", "test tiles"]].sort_values(["split", "test IoU %"], ascending=[True, False])
    """),
    md("### By category (IoU %)"),
    code("""
    per_cat = pd.DataFrame({n: pd.read_csv(f"{BASE}/{n}/test_per_category.csv", index_col=0)["iou"] * 100
                            for n in tested.index}).round(1)
    per_cat
    """),
    md("""
    ## 7. One run in full

    Every epoch of the new approach (`minutes` counts from the start of training). Change `RUN` to see another run.
    """),
    code("""
    RUN = "new_unet_effb0_better"
    display(pd.DataFrame(runs[RUN]["config"].items(), columns=["setting", "value"]).set_index("setting").T)
    hist[RUN]
    """),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    books = {
        "00_start_here.ipynb": NB00,
        "01_explore_dataset.ipynb": NB01,
        "03_train_unetplus.ipynb": NB03,
        "04_benchmark_models.ipynb": NB04,
        "05_large_scene_inference.ipynb": NB05,
        "06_review_data_issues.ipynb": NB06,
        "07_training_logs.ipynb": NB07,
    }
    for name, cells in books.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        for i, cell in enumerate(cells):
            cell.id = f"c{i:02d}"  # stable ids, so rebuilding changes only the cells that changed
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        nbf.write(nb, OUT / name)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
