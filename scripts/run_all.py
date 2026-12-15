"""Run the whole project in order, from the project folder.

    python scripts/run_all.py --quick          # the two pose matches: opens the dashboard on the full run's saved
                                               # results (quick_results/); nothing to compute
    python scripts/run_all.py --quick --rescore  # score the two matches here instead (models learned from them alone)
    python scripts/run_all.py                  # all matches: 01 pipeline, 02 validation, 03 SkillCorner runs, 04 zones (hours)
    python scripts/run_all.py --skip-analysis  # all matches, scoring only, then the dashboard
    python scripts/run_all.py --no-dashboard   # don't start the dashboard at the end

Quick mode keeps its own cache, results and figures (data/quick, figures/quick), so it never touches a full run.
Executed copies of the notebooks are written to data/executed (or data/quick/executed); the notebooks in the repo
stay clean.
"""
import argparse
import asyncio
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

if sys.platform == "win32":
    # Jupyter's messaging library prints a harmless "Proactor event loop" warning on Windows; this avoids it.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    warnings.filterwarnings("ignore", message=".*Proactor event loop.*")

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def run_notebook(name, out_dir):
    """Execute a notebook top to bottom (working folder: notebooks/) and save the executed copy in out_dir."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    t = time.time()
    print(f"\n=== {name} ===", flush=True)
    nb = nbformat.read(NB / name, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NB)}})
    try:
        client.execute()
    except CellExecutionError as exc:
        nbformat.write(nb, out_dir / name)
        msg = str(exc).strip().splitlines()
        sys.exit(f"{name} failed: {msg[-1] if msg else exc}\nThe executed copy, stopped at the failing cell, is in "
                 f"{(out_dir / name).relative_to(ROOT)}.")
    nbformat.write(nb, out_dir / name)
    print(f"=== {name} done in {(time.time() - t) / 60:.1f} min ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only the two pose matches, in separate folders")
    ap.add_argument("--skip-analysis", action="store_true", help="scoring only (01_pipeline; no 02-04)")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--rescore", action="store_true",
                    help="with --quick: score the two matches here instead of using quick_results/")
    a = ap.parse_args()
    if a.quick:                                 # the notebooks' kernels inherit this
        os.environ["SPACECREATION_QUICK"] = "1"
    else:
        os.environ.pop("SPACECREATION_QUICK", None)
    out = ROOT / "data" / ("quick" if a.quick else "") / "executed"
    out.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "data" / "opendata" / "data" / "matches").is_dir():
        sys.exit("No data yet: run `python scripts/get_data.py --quick` (or --pose for every match) first.")

    if a.rescore:
        os.environ["SPACECREATION_QUICK_LOCAL"] = "1"      # the dashboard reads these scores, not quick_results/
    else:
        os.environ.pop("SPACECREATION_QUICK_LOCAL", None)
    if a.quick and not a.rescore and (ROOT / "quick_results" / "runs.pkl").exists():
        print("Quick view: the full run's results for the two matches are saved in quick_results/, so there is "
              "nothing to compute. (python scripts/run_all.py --quick --rescore scores them here instead.)")
        if not a.no_dashboard:
            print("Starting the dashboard: it opens in your browser (Ctrl+C to stop)")
            subprocess.run([sys.executable, str(ROOT / "app" / "dashboard.py"), "--quick"])
        return

    t0 = time.time()
    run_notebook("01_pipeline.ipynb", out)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "extract_core.py")], check=True)
    if not a.quick and not a.skip_analysis:     # the pass-success model the suggestions use (a few minutes)
        print("\n=== fit_pass_model.py ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_pass_model.py")], check=True)
        print("\n=== fit_room_threshold.py ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_room_threshold.py")], check=True)
        # keep copies of the two fitted files in models/ (in the repository), so a fresh clone's quick run uses
        # the models fitted on all 20 matches
        import shutil
        (ROOT / "models").mkdir(exist_ok=True)
        for f in ("pass_model.pkl", "room_threshold.json"):
            if (ROOT / "data" / "outputs" / f).exists():
                shutil.copy(ROOT / "data" / "outputs" / f, ROOT / "models" / f)
        print("\n=== score_usable.py ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "score_usable.py")], check=True)
    # notebooks/extras/ is a record of earlier exploration and isn't run here
    # quick mode is for the dashboard only, which needs none of the analysis notebooks
    steps = ([] if a.quick else ["02_validation.ipynb", "03_skillcorner_runs.ipynb", "04_where_space_opens.ipynb"])
    if not a.skip_analysis:
        for name in steps:
            run_notebook(name, out)
    if not a.quick and not a.skip_analysis:     # the two quick matches' results, for the quick view
        print("\n=== export_quick_bundle.py ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_quick_bundle.py")], check=True)
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. Executed notebooks: {out.relative_to(ROOT)}")
    if not a.no_dashboard:
        dash = [sys.executable, str(ROOT / "app" / "dashboard.py")] + (["--quick"] if a.quick else [])
        print("Starting the dashboard: open http://127.0.0.1:8050 (Ctrl+C to stop)")
        subprocess.run(dash)


if __name__ == "__main__":
    main()
