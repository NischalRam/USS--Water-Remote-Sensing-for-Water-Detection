"""Copy what is published into a clone of the public GitHub repository, and prepare the trained weights.

    .venv/bin/python tools/export_release.py code    <clone>    # package, tests, tools, notebooks, licences, reports
    .venv/bin/python tools/export_release.py results <clone>    # results/cpu_study: logs, histories, scores, weights list
    .venv/bin/python tools/export_release.py weights <out_dir>  # <run>.pt per trained model, for the GitHub release

Only the files listed here are copied, so the imagery (data/), private files (docs/), old copies (trash/) and the
checkpoints with optimizer state (runs/*/state.pt) never leave this machine by accident. Absolute local paths are
replaced by paths relative to the project. Notebooks must have no outputs (they would contain imagery), except
the ones in KEEP_OUTPUTS, which only draw charts.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "cpu_study"

CODE_FILES = ["README.md", "LICENSE-DATA.md", "pyproject.toml", "LICENSE", "CITATION.cff", "reports/data_issues.csv", "reports/cpu_study_plan.md",
              "reports/cpu_study_results.csv", "reports/cpu_study_results.md"]
CODE_GLOBS = ["src/usswater/**/*.py", "src/usswater/resources/*.csv", "tests/*.py", "tools/*.py",
              "notebooks/*.ipynb", "reports/final_documents/*.md"]
KEEP_OUTPUTS = {"07_training_logs.ipynb"}
RUN_FILES = ["history.csv", "results.json", "results_tta.json", "test_per_tile.csv", "test_per_category.csv",
             "test_per_category_tta.csv"]
GITIGNORE = """\
# environments
.venv/
__pycache__/
*.egg-info/
.ipynb_checkpoints/
.pytest_cache/

# downloads and training outputs (trained weights are on the Releases page)
data/
runs/
*.zip
*.pt
*.pth
"""


def _clean(obj):
    """Replace absolute local paths by project-relative ones."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, str) and str(ROOT) in obj:
        return obj.replace(str(ROOT) + "/", "").replace(str(ROOT), ".")
    return obj


def _check_notebook(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    has_out = any(c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    if has_out and path.name not in KEEP_OUTPUTS:
        raise SystemExit(f"{path} has outputs (they may contain imagery): run tools/build_notebooks.py first")


def code(dest: Path) -> None:
    files = [ROOT / f for f in CODE_FILES]
    for g in CODE_GLOBS:
        files += [p for p in ROOT.glob(g) if "__pycache__" not in p.parts]
    for src in sorted(files):
        if src.suffix == ".ipynb":
            _check_notebook(src)
        out = dest / src.relative_to(ROOT)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = src.read_text(encoding="utf-8") if src.suffix in {".py", ".md", ".toml", ".cff", ".ipynb"} else None
        if text is not None and str(ROOT) in text:
            raise SystemExit(f"{src} contains the local path {ROOT}")
        shutil.copy2(src, out)
    (dest / ".gitignore").write_text(GITIGNORE)
    print(f"copied {len(files)} files to {dest}")


def results(dest: Path) -> None:
    out = dest / "results" / "cpu_study"
    n = 0
    for run in sorted(p for p in RUNS.iterdir() if (p / "results.json").exists()):
        (out / run.name).mkdir(parents=True, exist_ok=True)
        for f in RUN_FILES:
            src = run / f
            if not src.exists():
                continue
            if src.suffix == ".json":
                data = _clean(json.loads(src.read_text()))
                (out / run.name / f).write_text(json.dumps(data, indent=2) + "\n")
            else:
                shutil.copy2(src, out / run.name / f)
            n += 1
    # the study log, without 56,000 repeated harmless "NNPACK" CPU warnings and without local paths
    lines = (RUNS / "log.txt").read_text(encoding="utf-8").splitlines()
    keep = [_clean(line) for line in lines if "NNPACK" not in line]
    (out / "log.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
    manifest = RUNS.parent / "cpu_study_weights" / "weights.csv"
    if manifest.exists():
        shutil.copy2(manifest, out / "weights.csv")
    print(f"copied {n} result files and a {len(keep)}-line log to {out}")


def weights(dest: Path) -> None:
    import pandas as pd
    import torch

    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in sorted(p for p in RUNS.iterdir() if (p / "last.pt").exists() and (p / "results.json").exists()):
        ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        ckpt = {"state_dict": ckpt["state_dict"], "config": _clean(ckpt["config"]), "epoch": ckpt.get("epoch")}
        path = dest / f"{run.name}.pt"
        torch.save(ckpt, path)
        res = json.loads((run / "results.json").read_text())
        c = ckpt["config"]["train_config"]
        rows.append({"name": run.name, "model": c["model"], "split": c["split"], "epochs": c["epochs"],
                     "input_size": c["input_size"], "trained_on": "all training tiles" if not c.get("val_frac")
                     else f"training tiles minus {int(100 * c['val_frac'])}% kept for validation",
                     "test_iou": round(100 * res["micro_iou"], 2) if "micro_iou" in res else None,
                     "val_iou": round(100 * res["val_iou_last"], 2) if "val_iou_last" in res else None,
                     "size_MB": round(path.stat().st_size / 1e6, 1),
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f"{path.name:45s} {rows[-1]['size_MB']:7.1f} MB")
    pd.DataFrame(rows).to_csv(dest / "weights.csv", index=False)


if __name__ == "__main__":
    {"code": code, "results": results, "weights": weights}[sys.argv[1]](Path(sys.argv[2]))
