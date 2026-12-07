"""CPU study on this machine: the paper's models under a reduced protocol, and a search for a better approach.

Runs a queue of training runs one after another. Each run writes runs/cpu_study/<run>/results.json.
Finished runs are skipped and an interrupted run resumes from its last finished epoch, so after a
crash or reboot just start the queue again.

    nohup nice -n 10 .venv/bin/python tools/run_study.py run >> runs/cpu_study/log.txt 2>&1 &
    .venv/bin/python tools/run_study.py status
    .venv/bin/python tools/run_study.py summary        # writes reports/cpu_study_results.{csv,md}

Reduced paper protocol (``PAPER``): the paper's optimizer, loss, learning rate, batch size,
augmentation, number of epochs and pixel scale (tiles resized to 512 x 512), except that each training
step sees a random 256 x 256 crop of the resized tile instead of the whole tile (4x less compute).
Testing uses whole tiles, exactly as in the paper.

New approach: model selection on a validation set carved from the training tiles (the test set is
never used to choose), first between training recipes, then between ImageNet encoders. The winner is
trained on all training tiles and tested once, with and without test-time flips.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "runs" / "cpu_study"
DATA = ROOT / "data" / "uss-water"
REPORT = ROOT / "reports" / "cpu_study_results"

PAPER = dict(input_size=512, crop_size=256, epochs=60, batch_size=8, lr=1e-4, optimizer="adam",
             scheduler="none", augment="paper", pretrained=True)
BETTER = dict(optimizer="adamw", lr=3e-4, weight_decay=1e-4, scheduler="cosine", augment="strong")
RECIPES = {
    "paper": dict(PAPER),
    "better": dict(PAPER, **BETTER),
    "better_native": dict(PAPER, **BETTER, input_size=1000),  # full 0.3 m resolution instead of 0.6 m
}
SELECT = dict(val_frac=0.1, run_test=False, epochs=25, val_every=5)
CANDIDATES = ("unet_resnet34", "unet_effb0", "segformer_b2")  # ImageNet encoders tried with the best recipe
COMMON = dict(threads=8, workers=2, data_root=str(DATA))


def _results(name: str) -> dict | None:
    p = OUT / name / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def _best(names: list[str]) -> str | None:
    """Run whose final model scores best on the validation tiles, once all of them are finished. The final
    epoch counts, not the best one along the way: the final model is what the follow-up runs train and test."""
    res = {n: _results(n) for n in names}
    if any(r is None for r in res.values()):
        return None
    return max(res, key=lambda n: res[n]["val_iou_last"])


def plan() -> list[tuple[str, dict]]:
    """The queue, in order. Later steps appear once the results they depend on exist."""
    runs = [("pilot_segformer_b0", dict(PAPER, model="segformer_b0", epochs=2))]
    runs += [(f"paper_{m}", dict(PAPER, model=m)) for m in ("segformer_b0", "pspnet")]

    sel_recipe = [(f"select_segformer_b0_{k}", dict(v, **SELECT, model="segformer_b0")) for k, v in RECIPES.items()]
    runs += sel_recipe
    best = _best([n for n, _ in sel_recipe])
    if best:
        recipe = best.removeprefix("select_segformer_b0_")
        sel_model = [(f"select_{m}_{recipe}", dict(RECIPES[recipe], **SELECT, model=m)) for m in CANDIDATES]
        runs += sel_model
        winner = _best([best] + [n for n, _ in sel_model])
        if winner:
            cfg = dict(_results(winner)["config"], val_frac=0.0, run_test=True, val_every=1)
            model = cfg["model"]
            runs.append((f"new_{model}_{recipe}", cfg))
            runs.append((f"new_{model}_{recipe}_site_holdout", dict(cfg, split="site_holdout_v1")))

    # the paper-protocol baseline on new sites comes right after the new approach, so the two can be compared early
    runs.append(("paper_segformer_b0_site_holdout", dict(PAPER, model="segformer_b0", split="site_holdout_v1")))
    runs += [(f"paper_{m}", dict(PAPER, model=m)) for m in ("deeplabv3plus", "msresnet34", "unetplus")]
    runs.append(("paper_unetplus_site_holdout", dict(PAPER, model="unetplus", split="site_holdout_v1")))
    return runs


def _run_one(name: str, overrides: dict) -> None:
    from usswater.train import TrainConfig, train

    keep = set(TrainConfig.__dataclass_fields__)
    cfg = TrainConfig(**{k: v for k, v in {**overrides, **COMMON}.items() if k in keep})
    cfg.out_dir = str(OUT / name)
    print(f"\n=== {time.strftime('%Y-%m-%d %H:%M')} start {name}: {json.dumps(overrides)}", flush=True)
    res = train(cfg, progress=False)
    if cfg.run_test:
        _tta(name, cfg)
    key = "micro_iou" if cfg.run_test else "val_iou_last"
    print(f"=== {time.strftime('%Y-%m-%d %H:%M')} done {name}: {key}={res.get(key)}", flush=True)


def _tta(name: str, cfg) -> None:
    """Test again with flip test-time augmentation (results_tta.json)."""
    from usswater.evaluate import evaluate
    from usswater.metadata import load_metadata
    from usswater.predict import load_checkpoint
    from usswater.splits import files_for, load_split

    model, _ = load_checkpoint(OUT / name / "last.pt", "cpu")
    files = files_for(load_split(cfg.split), "test")
    summary, _, per_cat = evaluate(model, cfg.data_root, files, cfg.input_size, cfg.normalize,
                                   meta=load_metadata(), progress=False, tta=True)
    (OUT / name / "results_tta.json").write_text(json.dumps(summary, indent=2))
    per_cat.to_csv(OUT / name / "test_per_category_tta.csv")


def run() -> None:
    import torch

    torch.set_num_threads(COMMON["threads"])
    OUT.mkdir(parents=True, exist_ok=True)
    while True:
        todo = [(n, o) for n, o in plan() if _results(n) is None or
                (o.get("run_test", True) and not (OUT / n / "results_tta.json").exists())]
        if not todo:
            print("study complete", flush=True)
            break
        name, overrides = todo[0]
        if _results(name) is not None:  # trained and tested, only the TTA test is missing
            from usswater.train import TrainConfig

            keep = set(TrainConfig.__dataclass_fields__)
            _tta(name, TrainConfig(**{k: v for k, v in {**overrides, **COMMON}.items() if k in keep}))
            continue
        _run_one(name, overrides)
    summary()


def status() -> None:
    for name, o in plan():
        r = _results(name)
        st = OUT / name / "state.pt"
        if r is not None:
            score = (f"micro_iou={r['micro_iou']:.4f}" if o.get("run_test", True)
                     else f"val_iou_last={r['val_iou_last']:.4f} best={r['val_iou_best']:.4f}")
            print(f"done     {name:45s} {score}  ({(r.get('train_minutes') or 0)/60:.1f} h)")
        elif st.exists():
            import torch

            s = torch.load(st, map_location="cpu", weights_only=False)
            last = s["history"][-1]
            print(f"running  {name:45s} epoch {s['epoch']}/{o['epochs']}  loss={last['train_loss']:.4f}  "
                  f"{last['minutes']/60:.1f} h so far")
        else:
            print(f"waiting  {name}")


def summary() -> None:
    import pandas as pd

    from usswater.models import PAPER_TABLE4

    rows = []
    for name, o in plan():
        r = _results(name)
        if r is None or not o.get("run_test", True):
            continue
        t = json.loads((OUT / name / "results_tta.json").read_text()) if (OUT / name / "results_tta.json").exists() else {}
        c = r["config"]
        paper = PAPER_TABLE4.get(c["model"], {}) if c["split"] == "random_image_v1" and name.startswith("paper_") else {}
        rows.append({
            "run": name, "model": c["model"], "split": c["split"],
            # tiles tested when the run finished (site hold-out runs before 2026-12-06 include a removed tile)
            "test_tiles": sum(1 for _ in open(OUT / name / "test_per_tile.csv", encoding="utf-8")) - 1,
            "recipe": "paper (reduced)" if name.startswith("paper_") else name.split(c["model"] + "_", 1)[-1],
            "scale_m_per_px": round(0.3 * 1000 / c["input_size"], 2), "epochs": c["epochs"],
            "train_h": round((r.get("train_minutes") or 0) / 60, 1), "params_M": round(r["params_M"], 1),
            "IoU": 100 * r["micro_iou"], "F1": 100 * r["micro_f1"], "precision": 100 * r["micro_precision"],
            "recall": 100 * r["micro_recall"], "IoU_per_tile": 100 * r["macro_iou"], "mIoU_2class": 100 * r["miou_2class"],
            "IoU_TTA": 100 * t["micro_iou"] if t else None, "F1_TTA": 100 * t["micro_f1"] if t else None,
            "cpu_tiles_per_s": r.get("fps"), "paper_IoU": paper.get("iou"), "paper_F1": paper.get("f1"),
        })
    if not rows:
        print("no finished test runs yet")
        return
    df = pd.DataFrame(rows).round(2)
    REPORT.parent.mkdir(exist_ok=True)
    df.to_csv(REPORT.with_suffix(".csv"), index=False)
    REPORT.with_suffix(".md").write_text(df.to_markdown(index=False) if _has_tabulate() else df.to_string(index=False))
    print(df.to_string(index=False))


def _has_tabulate() -> bool:
    import importlib.util

    return importlib.util.find_spec("tabulate") is not None


if __name__ == "__main__":
    {"run": run, "status": status, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
