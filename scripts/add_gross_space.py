"""Gross and lost space for every credited movement, without rescoring everything: each credited movement is scored
again with core.score_run (the same code the pipeline runs) and its gross space (what the pull opened) and lost space
(what the pulled defenders now cover that they wouldn't have) are saved. gross - lost = the net `created` already in
the results, which is checked for every movement.

    python scripts/add_gross_space.py             # every match (from data/outputs)
    python scripts/add_gross_space.py --quick     # only the two quick matches

Writes data/outputs/space_gross.csv (run_index, created_gross, created_lost), which the loader merges in and
scripts/export_quick_bundle.py copies into quick_results/. Movements that pulled nobody have 0 for both. A full
rescore (01_pipeline.ipynb) computes both columns itself, and this file is then not needed.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spacecreation import core, loader  # noqa: E402

OUT_FILE = "space_gross.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only the two quick matches")
    a = ap.parse_args()
    loader.STARTUP_CACHE = False
    loader.init(ROOT, match_ids=list(core.QUICK_MATCHES) if a.quick else None, verbose=False)
    out = ROOT / "data" / "outputs"
    R = core.RUNS[core.RUNS.n_dragged.fillna(0) > 0]
    if a.quick:
        R = R[R.match_id.isin(core.QUICK_MATCHES)]
    print(f"{len(R):,} credited movements in {R.match_id.nunique()} matches", flush=True)
    rows, bad, t0 = [], 0, time.time()
    cache = loader.ContextCache(size=1)
    for n, (mid, g) in enumerate(R.groupby("match_id"), 1):
        ctx = cache.get(int(mid))
        for run in g.itertuples():
            s = core.score_run(ctx, run)
            if abs(s["created"] - run.created) > 1e-6 * max(1.0, abs(run.created)):
                bad += 1
            rows.append(dict(run_index=int(run.Index), created_gross=s["created_gross"],
                             created_lost=s["created_lost"], created_check=s["created"]))
        print(f"match {n} of {R.match_id.nunique()} ({mid}): {len(g):,} movements, {time.time() - t0:.0f} s",
              flush=True)
    G = pd.DataFrame(rows)
    f = out / OUT_FILE
    if f.exists():                                     # keep other matches' rows from an earlier run
        old = pd.read_csv(f)
        G = pd.concat([old[~old.run_index.isin(G.run_index)], G], ignore_index=True)
    G.to_csv(f, index=False)
    print(f"Saved {len(G):,} rows to {f.relative_to(ROOT)}"
          + (f"; WARNING: {bad} movements didn't reproduce their stored net space" if bad else
             "; every movement reproduced its stored net space"))


if __name__ == "__main__":
    main()
