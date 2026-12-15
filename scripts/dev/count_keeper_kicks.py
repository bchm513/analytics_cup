"""How much would leaving out long keeper kicks from open play change? (review set 9, R10: a keeper's punt or long kick
after a catch plays like a goal kick, but isn't a set-piece restart, so its aerial phase is scored as open play.)

For every keeper possession that ends in a long pass (SkillCorner's pass_range "long", or at least KEEPER_LONG_M) and
isn't already a set-piece restart (loader.KEEPER_LONG_M), it builds the same window the set-piece rule uses (from the keeper's possession
until three real touches later, at most 20 s) and counts the movements in it: all of them, the credited ones, and the
ones in the review pool. Reads saved results only: takes seconds, nothing is changed. (Since review set 9 these
windows are left out like set pieces: loader.KEEPER_KICKS_AS_SET_PIECE; this script counts what that removes.)

    python scripts/dev/count_keeper_kicks.py
    python scripts/dev/count_keeper_kicks.py --list 15      # also list the windows with the most credited movements
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spacecreation import loader, review  # noqa: E402

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", type=int, default=0, help="list this many windows with the most credited movements")
    a = ap.parse_args()
    loader.KEEPER_KICKS_AS_SET_PIECE = False         # count against the movements they would remove
    core = loader.init(ROOT, verbose=False)
    R = core.RUNS[core.RUNS.kind.isin(["off_ball", "carry"])]
    R = R[~R.set_piece.fillna(False).astype(bool)]                 # already left out as set pieces
    credited = (R.n_dragged.fillna(0) > 0) & (R.created_opp_half.fillna(0) > review.MIN_SPACE)
    settled = ~(R.poss_spell_s < 3.0) if "poss_spell_s" in R else pd.Series(True, R.index)
    on_cam = R.runner_detected.fillna(1) >= 0.5 if "runner_detected" in R else pd.Series(True, R.index)
    pool = credited & settled & on_cam
    clock = review.event_clock(core)
    hit = pd.Series(False, R.index)
    rows, n_kicks = [], 0
    for mid in sorted(R.match_id.unique()):
        W = loader.keeper_kick_windows(int(mid))
        n_kicks += len(W)
        g = R[R.match_id == mid]
        for f0, f1, team, dist in W:
            m = (g.frame_start <= f1) & (g.frame_end >= f0)
            hit.loc[g.index[m]] = True
            rows.append(dict(match=int(mid), clock=clock(int(mid), f0), team=core.team_names.get(team, str(team)),
                             kick_m=round(dist, 0) if dist == dist else None, window_s=round((f1 - f0) / 10, 1),
                             movements=int(m.sum()), credited=int((m & credited.loc[g.index]).sum()),
                             in_pool=int((m & pool.loc[g.index]).sum())))
    print(f"{n_kicks:,} long keeper kicks from open play in {R.match_id.nunique()} matches "
          f"({n_kicks / max(R.match_id.nunique(), 1):.1f} a match)")
    print(f"Movements in their windows: {int(hit.sum()):,} of {len(R):,} ({hit.mean():.1%})")
    print(f"  credited (pulled a defender and opened space): {int((hit & credited).sum()):,} "
          f"of {int(credited.sum()):,} ({(hit & credited).sum() / max(credited.sum(), 1):.1%})")
    print(f"  in the review pool: {int((hit & pool).sum()):,} of {int(pool.sum()):,} "
          f"({(hit & pool).sum() / max(pool.sum(), 1):.1%})")
    if a.list and rows:
        D = pd.DataFrame(rows).sort_values(["in_pool", "credited"], ascending=False).head(a.list)
        print("\n" + D.to_string(index=False))


if __name__ == "__main__":
    main()
