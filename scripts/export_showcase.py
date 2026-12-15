"""Work out the showcase plays (app/showcase.csv) once, ahead of time, and save them in quick_results/ so the quick
view opens them at once, with nothing to compute on the grader's machine.

    python scripts/export_showcase.py      # after scripts/export_quick_bundle.py (which runs this at its end)

Rerun it after changing app/showcase.csv. It loads the dashboard the quick way (from quick_results/, the tracking
from data/opendata), computes each showcase play exactly as a click would, and writes
quick_results/showcase_plays.json.gz (about 0.1 MB a play). Plays not in the file are still computed on click, or
in the background once the dashboard is up.
"""
import gzip
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NAME = "showcase_plays.json.gz"


def main():
    if not (ROOT / "quick_results" / "runs.pkl").exists():
        sys.exit("No quick_results/ yet: run python scripts/export_quick_bundle.py first.")
    os.environ["SPACECREATION_QUICK"] = "1"
    os.environ.pop("SPACECREATION_QUICK_LOCAL", None)
    sys.argv = ["dashboard.py", "--quick", "--no-browser", "--no-splash"]
    sys.path.insert(0, str(ROOT / "app"))
    spec = importlib.util.spec_from_file_location("dashboard", ROOT / "app" / "dashboard.py")
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)                        # loads the data as the quick view does; no server starts
    from plotly.utils import PlotlyJSONEncoder
    todo = D.SHOWCASE[:D.PRELOAD]
    if not todo:
        sys.exit("No showcase plays matched (app/showcase.csv): nothing to save.")
    plays, t0 = {}, time.time()
    for n, k in enumerate(todo, 1):
        plays[str(k)] = D.precompute_play(k)
        print(f"Showcase play {n} of {len(todo)} done ({time.time() - t0:.0f} s)", flush=True)
    body = json.dumps(dict(pipeline_version=D.core.PIPELINE_VERSION, plays=plays), cls=PlotlyJSONEncoder)
    out = ROOT / "quick_results" / OUT_NAME
    out.write_bytes(gzip.compress(body.encode()))
    print(f"Saved {len(plays)} showcase plays to {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
