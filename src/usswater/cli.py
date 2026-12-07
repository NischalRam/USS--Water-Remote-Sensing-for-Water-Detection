"""Command line: ``usswater <command> --help``.

    usswater download --dest data/uss-water
    usswater train --model unetplus --data-root data/uss-water --out runs/unetplus
    usswater weights                                   # list the published trained models
    usswater evaluate --checkpoint new_unet_effb0_better --data-root data/uss-water
    usswater predict --checkpoint new_unet_effb0_better --input scene.tif --output scene_water.png
    usswater fix-names --data-root data/uss-water
    usswater metadata --data-root data/uss-water --out src/usswater/resources/uss_water_metadata.csv
    usswater splits --out-dir src/usswater/resources
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path


def _add_train(sub):
    from .train import TrainConfig

    p = sub.add_parser("train", help="train a model with the paper's settings, then evaluate on the test split")
    for f in fields(TrainConfig):
        if f.name == "extra":
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            typ = {"int": int, "float": float}.get(str(f.type), str)
            p.add_argument(flag, type=typ, default=f.default)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="usswater", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="download images and masks")
    p.add_argument("--dest", default="data/uss-water")
    p.add_argument("--source", default="default")
    p.add_argument("--force", action="store_true")

    _add_train(sub)

    weights_help = "name of published weights (see `usswater weights`) or path to a checkpoint such as runs/x/last.pt"
    sub.add_parser("weights", help="list the published trained models")

    p = sub.add_parser("evaluate", help="score a checkpoint on a split (full-resolution tiles)")
    p.add_argument("--checkpoint", required=True, help=weights_help)
    p.add_argument("--data-root", default="data/uss-water")
    p.add_argument("--split", default=None, help="default: the split the model was trained on")
    p.add_argument("--subset", default="test")
    p.add_argument("--out", default=None, help="folder for results.json and per-tile CSV")
    p.add_argument("--device", default=None)

    p = sub.add_parser("predict", help="water mask for any RGB image or large scene")
    p.add_argument("--checkpoint", required=True, help=weights_help)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True, help=".png, or .tif to keep GeoTIFF georeferencing")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--block", type=int, default=2000)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--device", default=None)

    p = sub.add_parser("fix-names", help="update an older copy: rename tiles with 2024 file names, set aside removed tiles")
    p.add_argument("--data-root", default="data/uss-water")
    p.add_argument("--trash", default=None, help="folder to keep a copy of the original files")

    p = sub.add_parser("metadata", help="rebuild the metadata table from the masks")
    p.add_argument("--data-root", default="data/uss-water")
    p.add_argument("--out", default="uss_water_metadata.csv")

    p = sub.add_parser("splits", help="rebuild the published split files from the metadata")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--seed", type=int, default=42)

    a = ap.parse_args(argv)

    if a.cmd == "download":
        from .download import download

        download(a.dest, a.source, a.force)
    elif a.cmd == "train":
        from .train import TrainConfig, train

        cfg = TrainConfig(**{k: v for k, v in vars(a).items() if k != "cmd"})
        res = train(cfg)
        print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2, default=str))
    elif a.cmd == "weights":
        from .predict import PRETRAINED, PRETRAINED_URLS

        for name, (_, what) in PRETRAINED.items():
            print(f"{name:36s} {what}")
        print(f"\nFiles: {PRETRAINED_URLS[next(iter(PRETRAINED))].rsplit('/', 1)[0]}/<name>.pt")
    elif a.cmd == "evaluate":
        from .evaluate import benchmark_speed, evaluate
        from .metadata import load_metadata
        from .predict import load_model
        from .splits import files_for, load_split

        model, cfg = load_model(a.checkpoint, a.device)
        files = files_for(load_split(a.split or cfg.get("split", "random_image_v1")), a.subset)
        summary, per_tile, per_cat = evaluate(model, a.data_root, files, cfg["input_size"], cfg["normalize"],
                                              meta=load_metadata())
        summary.update(benchmark_speed(model, input_size=cfg["input_size"]))
        print(json.dumps(summary, indent=2))
        if len(per_cat):
            print(per_cat.round(4).to_string())
        if a.out:
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(json.dumps(summary, indent=2))
            per_tile.to_csv(out / "per_tile.csv", index=False)
            per_cat.to_csv(out / "per_category.csv")
    elif a.cmd == "predict":
        from .data import read_image
        from .predict import load_model, predict_large_scene, save_mask, to_mask

        model, cfg = load_model(a.checkpoint, a.device)
        image = read_image(a.input)
        prob = predict_large_scene(model, image, block=a.block, overlap=a.overlap,
                                   input_size=cfg["input_size"], normalize=cfg["normalize"])
        mask = to_mask(prob, a.threshold)
        save_mask(mask, a.output, reference=a.input if a.output.lower().endswith((".tif", ".tiff")) else None)
        print(f"saved {a.output}: {100 * mask.mean():.1f}% water")
    elif a.cmd == "fix-names":
        from .download import fix_filenames

        if not fix_filenames(a.data_root, a.trash):
            print(f"{a.data_root} is already up to date.")
    elif a.cmd == "metadata":
        from .metadata import build_metadata

        df = build_metadata(a.data_root)
        df.to_csv(a.out, index=False)
        print(f"wrote {a.out}: {len(df)} tiles, {df.site_id.nunique()} sites, {df.state.nunique()} states")
    elif a.cmd == "splits":
        from .metadata import load_metadata
        from .splits import SPLITS, describe, random_image_split, site_holdout_split

        meta = load_metadata()
        out = Path(a.out_dir)
        for name, fn in (("random_image_v1", random_image_split), ("site_holdout_v1", site_holdout_split)):
            df = fn(meta, seed=a.seed)
            df.to_csv(out / SPLITS[name], index=False)
            print(name)
            print(describe(df).to_string(), "\n")


if __name__ == "__main__":
    main()
