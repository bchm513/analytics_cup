"""Would the "pulled by another teammate" rule (core.OTHER_PULL_RULE) take credit away from the right movements?
(review set 11: R13 and R27, where the defender was pulled by a different attacker than the credited mover.)

Nothing is rescored. For every credited (movement, defender) pair in the saved results, it asks core.attribute_pull
the same question scoring would ask with the rule on: does another attacking outfield player, who moved at least
OTHER_MIN_MOVE_M himself, explain the defender's movement OTHER_PULL_MARGIN times better than the mover? Then it
compares those flags with your review answers ("dragged_correct") from every saved review set, so you can see
whether it removes the credits you marked wrong without removing many you marked right.

    python scripts/dev/check_other_pulls.py                     # all matches; a few minutes
    python scripts/dev/check_other_pulls.py --margin 1.5        # try a stricter margin
    python scripts/dev/check_other_pulls.py --movers-only       # only teammates making their own movement then
    python scripts/dev/check_other_pulls.py --quick
"""
from __future__ import annotations

import argparse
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


def ids(v):
    if isinstance(v, str):                          # "[np.int64(123), 456]" from a csv
        v = re.findall(r"\d+", re.sub(r"np\.\w+\(", "", v))
    return [int(x) for x in (v if v is not None and not (isinstance(v, float) and np.isnan(v)) else [])]


def flags(core, loader, movers_only=False):
    """One row per credited (movement, defender): who explains his movement best, and the kind of answer."""
    ALL = core.RUNS
    R = ALL[ALL.dragged_ids.map(lambda v: len(ids(v)) > 0)]
    cache, rows = loader.ContextCache(size=1), []
    for m in sorted(R.match_id.unique()):
        ctx = cache.get(int(m))
        trk = ctx.trk
        for run in R[R.match_id == m].itertuples():
            a, e = int(run.idx_start), int(run.idx_end)
            jj = np.flatnonzero(trk.player_ids == run.player_id)
            if not len(jj):
                continue
            j = int(jj[0])
            st = core.frame_state(trk, e, run.team_id)
            car = core.ball_carrier(st, trk)
            car_col = None if car is None or car == int(run.player_id) else int(np.flatnonzero(trk.player_ids == car)[0])
            others = [c for c in st["att"] if c not in (j, car_col) and ctx.role.get(trk.player_ids[c]) != "GK"]
            if movers_only:                      # only teammates whose own movement overlaps this one in time
                M = ALL[(ALL.match_id == m) & (ALL.team_id == run.team_id) & (ALL.player_id != run.player_id)
                        & (ALL.frame_start <= run.frame_end) & (ALL.frame_end >= run.frame_start)]
                mv = set(M.player_id.astype(int))
                others = [c for c in others if int(trk.player_ids[c]) in mv]
            for d in ids(run.dragged_ids):
                dc = np.flatnonzero(trk.player_ids == d)
                if not len(dc):
                    continue
                who, kind = core.attribute_pull(ctx, run.team_id, int(dc[0]), [j], a, e, car_col, others)
                rows.append(dict(run_index=run.Index, match_id=int(m), mover=int(run.player_id), defender_id=d,
                                 kind=kind, explained_by=who, other=kind == "other"))
    return pd.DataFrame(rows)


def reviews(core):
    """Every saved review case with a dragged_correct answer (per-defender sets carry defender_id)."""
    out = []
    for d in sorted((Path(core.OUT_DIR).parent / "reviews").glob("*")):
        c, a = d / "cases.csv", d / "answers.csv"
        if not (c.exists() and a.exists()):
            continue
        C, A = pd.read_csv(c), pd.read_csv(a)
        if "dragged_correct" not in A:
            continue
        X = C.merge(A[["case_id", "dragged_correct", "notes"]], on="case_id")
        X["set"] = d.name
        out.append(X)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--margin", type=float, default=None, help="OTHER_PULL_MARGIN to try (default: core's)")
    ap.add_argument("--min-move", type=float, default=None, help="OTHER_MIN_MOVE_M to try (default: core's)")
    ap.add_argument("--movers-only", action="store_true",
                    help="only test teammates who were making their own detected movement at the same time")
    a = ap.parse_args()
    if a.quick:
        os.environ["SPACECREATION_QUICK"] = "1"
    from spacecreation import loader
    core = loader.init(ROOT, verbose=False)
    if a.margin is not None:
        core.OTHER_PULL_MARGIN = a.margin
    if a.min_move is not None:
        core.OTHER_MIN_MOVE_M = a.min_move
    print(f"Pipeline {core.PIPELINE_VERSION} · margin {core.OTHER_PULL_MARGIN} · teammate moved ≥ "
          f"{core.OTHER_MIN_MOVE_M} m{' · movers only' if a.movers_only else ''}\n")
    F = flags(core, loader, a.movers_only)
    if not len(F):
        sys.exit("No credited movements in the saved results.")
    lost = F.groupby("run_index").other.all()
    print(f"Credited defender pulls: {len(F):,}. Another teammate explains it better: {F.other.sum():,} "
          f"({F.other.mean():.1%}).")
    print(f"Credited movements: {len(lost):,}. Would lose every credit (no space at all): {lost.sum():,} "
          f"({lost.mean():.1%}).\n")

    V = reviews(core)
    if not len(V):
        print("No saved review answers to compare with.")
        return
    if "pipeline_version" in V:                     # run numbers and credits belong to one pipeline version
        same = V.pipeline_version.astype(str) == str(core.PIPELINE_VERSION)
        if (~same).any():
            print(f"Skipping {int((~same).sum())} review cases drawn on another pipeline version.\n")
        V = V[same]
    per = V[V.get("defender_id").notna()] if "defender_id" in V else V.iloc[0:0]
    team = V.drop(per.index)
    rows = []
    if len(per):
        P = per.merge(F, left_on=["run_index", "defender_id"], right_on=["run_index", "defender_id"], how="left")
        rows.append(P.assign(flagged=P.other.fillna(False).astype(bool)))
    if len(team):
        anyf = F.groupby("run_index").other.any().rename("flagged")
        T = team.merge(anyf, left_on="run_index", right_index=True, how="left")
        rows.append(T.assign(flagged=T.flagged.fillna(False).astype(bool)))
    if not rows:
        print("No review cases from this pipeline version to compare with.")
        return
    X = pd.concat(rows, ignore_index=True)
    X = X[X.dragged_correct.isin(["y", "n"])]
    print("Review cases you decided (dragged_correct y/n) against the rule's flag:\n")
    print(pd.crosstab(X.dragged_correct.map({"y": "you: right", "n": "you: wrong"}),
                      X.flagged.map({True: "rule: someone else", False: "rule: keep"})).to_string())
    print("\nCases you marked wrong:")
    for r in X[X.dragged_correct == "n"].itertuples():
        print(f"  {r.set} {r.case_id}: {'FLAGGED' if r.flagged else 'kept   '}  {r.notes if isinstance(r.notes, str) else ''}")
    fp = X[(X.dragged_correct == "y") & X.flagged]
    if len(fp):
        print("\nCases you marked right that the rule would take away:")
        for r in fp.itertuples():
            print(f"  {r.set} {r.case_id}")


if __name__ == "__main__":
    main()
