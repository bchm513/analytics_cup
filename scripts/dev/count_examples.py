"""Count the examples (movements and team plays) across every scored match, and what a final blind review of a given
share of them would take. Reads the saved results of the current PIPELINE_VERSION; nothing is rescored, so it takes
seconds once the results are cached (run notebooks/01_pipeline.ipynb or scripts/run_all.py first).

    python scripts/dev/count_examples.py                   # totals, review-pool sizes, 5% and 10% of the pool
    python scripts/dev/count_examples.py --pct 5 10 15     # other shares
    python scripts/dev/count_examples.py --by-match        # also one row per match

"Reviewable" uses the same rules as the dashboard's *Draw a new review set*: off-ball movements and carries, no
set-piece restarts, settled possession (a team spell on the ball of at least 3 s), the mover on camera for at least
half the movement, and credited (pulled a defender and opened space above the noise floor, so there are contours to
judge). Team plays count when their space is above the same floor.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spacecreation import loader, review  # noqa: E402


def wilson_half_width(n: int, p: float = 0.9, z: float = 1.96) -> float:
    """Half-width of a 95% interval for a yes-rate around p from n answers (how precise the final number would be)."""
    if n <= 0:
        return float("nan")
    centre_sd = math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return z * centre_sd / (1 + z * z / n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pct", type=float, nargs="+", default=[5, 10], help="shares of the review pool to size (percent)")
    ap.add_argument("--by-match", action="store_true", help="also print one row per match")
    ap.add_argument("--settled", type=float, default=3.0, help="settled-possession seconds, as in the review tool")
    a = ap.parse_args()

    core = loader.init(ROOT, verbose=False)
    R = core.RUNS
    print(f"Pipeline {core.PIPELINE_VERSION} · {R.match_id.nunique()} matches\n")

    # ---- every movement the pipeline scored
    moves = R[R.kind.isin(["off_ball", "carry"])]
    set_piece = moves["set_piece"].fillna(False).astype(bool) if "set_piece" in moves else pd.Series(False, moves.index)
    unsettled = (moves.poss_spell_s < a.settled) if "poss_spell_s" in moves else pd.Series(False, moves.index)
    on_camera = moves.runner_detected.fillna(1) >= 0.5 if "runner_detected" in moves else pd.Series(True, moves.index)
    stands_out = (moves.abnormal.fillna(True).astype(bool) if "abnormal" in moves
                  else pd.Series(True, moves.index))
    pulled = moves.n_dragged.fillna(0) > 0
    space = moves.created_opp_half.fillna(0) > review.MIN_SPACE
    pool = moves[~set_piece & ~unsettled & on_camera & pulled & space & loader.long_enough(moves)]

    # ---- team plays (built from the saved movements and passes, the same way the dashboard does)
    parts = []
    for mid, g in moves[~set_piece].groupby("match_id"):
        P = core.PASSES[core.PASSES.match_id == mid] if len(core.PASSES) else core.PASSES
        T = core.build_team_plays(g, P)
        if len(T):
            parts.append(T.assign(match_id=int(mid)))
    TP = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["match_id", "space"])
    tp_pool = TP[TP.space > review.MIN_SPACE] if len(TP) else TP

    # set-piece windows count only real possessions (loader.real_possessions): how many were the ball flying over
    n_pp = n_air = 0
    for mid in R.match_id.unique():
        ev = core.load_events(int(mid))
        pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
        real = loader.real_possessions(int(mid), pp)
        n_pp, n_air = n_pp + len(pp), n_air + int((~real).sum())

    rows = [
        ("Movements scored", len(moves)),
        ("  off-ball", int((moves.kind == "off_ball").sum())),
        ("  carries", int((moves.kind == "carry").sum())),
        ("  during a set piece or long keeper kick (left out)", int(set_piece.sum())),
        ("  in unsettled possession (left out)", int((unsettled & ~set_piece).sum())),
        ("  not standing out from the team's shift (not runs: left out of the list and the draws)",
         int((~stands_out & ~set_piece & ~unsettled).sum())),
        (f"  pass within {loader.MIN_LIVE_S:.1f} s of the start (too short: left out of the list and the draws)",
         int((~loader.long_enough(moves) & stands_out & ~set_piece & ~unsettled).sum())),
        ("Pulled a defender", int(pulled.sum())),
        ("Pulled a defender and opened space", int((pulled & space).sum())),
        ("Reviewable movements (the review pool)", len(pool)),
        ("Team plays", len(TP)),
        ("Reviewable team plays (opened space)", len(tp_pool)),
        ("Fly-over possessions (skipped in set-piece windows)", n_air),
    ]
    w = max(len(r[0]) for r in rows)
    for lab, v in rows:
        print(f"{lab:<{w}}  {v:>8,}")
    if n_pp and not n_air:
        print("  (none found: the tracking may have no ball height, so every possession counts as real)")

    total = len(pool) + len(tp_pool)
    print(f"\nReview pool, movements + team plays: {total:,}")
    print(f"{'share':>6}  {'cases':>6}  {'± at 90% yes':>13}  (95% interval half-width for a yes-rate near 90%)")
    for pct in a.pct:
        n = int(round(total * pct / 100))
        print(f"{pct:>5g}%  {n:>6,}  {100 * wilson_half_width(n):>11.1f} pts")
    print("For reference: 150 cases ≈ ±5 pts, 400 cases ≈ ±3 pts, whatever the pool size.")

    if a.by_match:
        names = core.team_names
        per = pd.DataFrame({
            "movements": moves.groupby("match_id").size(),
            "reviewable": pool.groupby("match_id").size(),
            "team_plays": TP.groupby("match_id").size() if len(TP) else pd.Series(dtype=int),
            "reviewable_team_plays": tp_pool.groupby("match_id").size() if len(tp_pool) else pd.Series(dtype=int),
        }).fillna(0).astype(int)
        teams = moves.groupby("match_id").team_id.unique()
        per.insert(0, "teams", [" v ".join(names.get(int(t), str(t)) for t in teams.get(m, [])) for m in per.index])
        print("\nPer match:")
        print(per.to_string())


if __name__ == "__main__":
    main()
