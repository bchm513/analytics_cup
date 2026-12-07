"""Usable space for every credited movement: the space it opened at its peak, weighted by how good the best pass into
each pocket of it is (core.find_beneficiary: pocket space x chance the pass works x chance the team keeps the ball
given the free room there). The raw space (`created_opp_half`) stays as it is; this adds the realistic part of it.

    python scripts/score_usable.py            # all credited movements (about 20 minutes on 20 matches)
    python scripts/score_usable.py --quick    # the two quick matches

Writes data/outputs/usable_space.csv, merged into the movements by loader.init: usable_share (the usable part of the
opened space at the peak, 0-1), usable_space (created_opp_half x usable_share, so it compares with the raw space),
and the main suggestion's pass_p, keep and room_m2. Run it after fit_pass_model.py and fit_room_threshold.py (run_all does).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        os.environ["SPACECREATION_QUICK"] = "1"
    from spacecreation import loader, review
    core = loader.init(ROOT, verbose=False)
    R = core.RUNS
    R = R[R.kind.isin(["off_ball", "carry"]) & (R.n_dragged > 0) & (R.created_opp_half.fillna(0) > review.MIN_SPACE)]
    if "set_piece" in R:
        R = R[~R.set_piece.fillna(False).astype(bool)]
    opts = dict(core_frac=core.SUGGEST_CORE_FRAC, free_floor=core.SUGGEST_FREE_FLOOR, pockets=True, offside=True,
                exclude_carrier=True, center_target=True)        # as the dashboard draws them
    cache, rows, t0 = loader.ContextCache(size=1), [], time.time()
    mids = sorted(R.match_id.unique())
    print(f"Usable space for {len(R):,} credited movements in {len(mids)} matches...", flush=True)
    for n, mid in enumerate(mids, 1):
        t = time.time()
        ctx = cache.get(int(mid))
        for run in R[R.match_id == mid].itertuples():
            pk, _ = core.space_peak(ctx, run)
            sc = core.run_scene(ctx, run, pk, with_created=True)
            b = core.find_beneficiary(ctx, run, pk, sc["created"], **opts)
            if b is None:                      # space opened, but nobody can use it at the peak
                rows.append(dict(run_index=int(run.Index), usable_share=0.0, usable_space=0.0, pass_p=np.nan,
                                 keep=np.nan, room_m2=np.nan))
                continue
            top = b["ranking"].iloc[0]
            share = b["usable_value"] / b["space_value"] if b["space_value"] > 0 else 0.0
            # in the same units as created_opp_half: the credited space, times the share of it that is usable
            rows.append(dict(run_index=int(run.Index), usable_share=share,
                             usable_space=float(run.created_opp_half) * share,
                             pass_p=float(top.pass_p), keep=float(top.keep), room_m2=float(top.room_m2)))
        print(f"  {n}/{len(mids)} match {mid} ({time.time() - t:.0f}s)", flush=True)
    U = pd.DataFrame(rows).assign(pipeline_version=core.PIPELINE_VERSION)
    U.to_csv(core.OUT_DIR / loader.USABLE_FILE, index=False)
    share = U.usable_share
    print(f"\nSaved {core.OUT_DIR / loader.USABLE_FILE} ({len(U):,} movements, {(time.time() - t0) / 60:.1f} min). "
          f"Usable share of the opened space at the peak: median {share.median():.0%} "
          f"(25–75%: {share.quantile(.25):.0%}–{share.quantile(.75):.0%}).")


if __name__ == "__main__":
    main()
