r"""Execute the notebooks with nbclient, writing executed copies to OUT_DIR.

    USSWATER_QUICK=1 USSWATER_DATA=$PWD/data/uss-water USSWATER_RUNS=/tmp/nbruns \
    USSWATER_CHECKPOINT=/tmp/nbruns/unetplus/last.pt .venv/bin/python tools/run_notebooks.py notebooks OUT_DIR

Order matters: 03 trains the checkpoint that 04, 00 and 05 load (unless USSWATER_CHECKPOINT is unset:
then they download the published weights). 07 reads results/cpu_study, so run it inside a clone of the public repository.
"""
import sys, time, nbformat
from pathlib import Path
from nbclient import NotebookClient
nb_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
order = ["01_explore_dataset", "03_train_unetplus", "04_benchmark_models", "00_start_here", "05_large_scene_inference", "06_review_data_issues", "07_training_logs"]
ok = True
for name in order:
    nb = nbformat.read(nb_dir / f"{name}.ipynb", as_version=4)
    t = time.time()
    try:
        NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(nb_dir)}}).execute()
        print(f"PASS {name}  ({time.time()-t:.0f}s)", flush=True)
    except Exception as e:
        ok = False
        print(f"FAIL {name}: {type(e).__name__}: {str(e)[-1500:]}", flush=True)
    nbformat.write(nb, out_dir / f"{name}.ipynb")
sys.exit(0 if ok else 1)
