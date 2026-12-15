"""How many movements in the review pool are too short to judge or open too little space? (review set 13: R09 "really
short timeframe", R15 "single frame", R21 "very little space", R23 "the space created was very small").

Nothing is rescored or changed. For every credited movement the blind review can draw (same filters as a new set),
it measures
  live window: seconds from the movement's start to his team's next pass (when the drawing stops; none = no pass)
  space:       created_opp_half, the space number the pool is ranked by (xT·m², opponent's half)
and prints how much of the pool each floor would remove, then the review cases whose notes say short or small, so a
floor can be set where those cases sit.

    python scripts/dev/check_short_small.py
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

NOTE = re.compile(r"short|single frame|little|small|limited|tiny|not much", re.I)


def pool(core, review):
    R = core.RUNS
    R = R[R.kind.isin(["off_ball", "carry"])]
    for col in ("set_piece", "corner"):
        if col in R:
            R = R[~R[col].fillna(False).astype(bool)]
    if "poss_spell_s" in R:
        R = R[~(R.poss_spell_s < 3.0)]
    det = R.runner_detected.fillna(1) if "runner_detected" in R else 1.0
    return R[(det >= 0.5) & (R.n_dragged > 0) & (R.created_opp_half > review.MIN_SPACE)]


def live_window(core, R):
    """Seconds from each movement's start to his team's first pass at or after it (NaN when there is none)."""
    P = core.PASSES[["match_id", "team_id", "frame_pass"]].sort_values("frame_pass")
    out = pd.Series(np.nan, index=R.index)
    for (m, t), g in R.groupby(["match_id", "team_id"]):
        f = P[(P.match_id == m) & (P.team_id == t)].frame_pass.to_numpy()
        if not len(f):
            continue
        k = np.searchsorted(f, g.frame_start.to_numpy())
        ok = k < len(f)
        out.loc[g.index[ok]] = (f[k[ok]] - g.frame_start.to_numpy()[ok]) / core.FPS
    return out


def main():
    from spacecreation import loader, review
    core = loader.init(ROOT, verbose=False)
    R = pool(core, review).copy()
    R["live_s"] = live_window(core, R)
    n = len(R)
    print(f"Pipeline {core.PIPELINE_VERSION}: {n:,} credited movements the blind review can draw.\n")
    print("Live window (movement start to his team's next pass):")
    print(f"  median {R.live_s.median():.1f} s; no pass in the data: {R.live_s.isna().mean():.1%}")
    for s in (0.3, 0.5, 1.0, 1.5, 2.0):
        print(f"  under {s:.1f} s: {(R.live_s < s).mean():6.1%}  ({int((R.live_s < s).sum()):,})")
    print("\nSpace (created_opp_half, xT·m²):")
    print(f"  median {R.created_opp_half.median():.3f}")
    for v in (0.002, 0.005, 0.01, 0.02, 0.05):
        print(f"  under {v:<5}: {(R.created_opp_half < v).mean():6.1%}  ({int((R.created_opp_half < v).sum()):,})")

    rows = []
    for d in sorted((Path(core.OUT_DIR).parent / "reviews").glob("*")):
        c, a = d / "cases.csv", d / "answers.csv"
        if not (c.exists() and a.exists()):
            continue
        C = pd.read_csv(c).merge(pd.read_csv(a)[["case_id", "notes"]], on="case_id")
        C = C[C.notes.fillna("").str.contains(NOTE)]
        if "pipeline_version" in C:
            C = C[C.pipeline_version.astype(str) == str(core.PIPELINE_VERSION)]
        for r in C.itertuples():
            live = R.live_s.get(r.run_index, np.nan) if r.run_index in R.index else np.nan
            rows.append(f"  {d.name} {r.case_id}: live {live:.1f} s, space {r.created_opp_half:.4f}  \"{r.notes}\"")
    print("\nReview cases whose notes say short or small (this pipeline version):")
    print("\n".join(rows) if rows else "  none")


if __name__ == "__main__":
    main()
