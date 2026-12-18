"""Where would a minimum pull, or a stricter run test, separate the reviewer's "yes" and "no" answers? (review set 15:
credited pulls that leave the defender in a reasonable position, "minimal pull, minimal space"; and movements that
only follow the play.)

Nothing is rescored or changed. It reads every review set from this pipeline version that has checklist-2 answers
and measures, at the end of each movement (the frame scoring uses):

  For each credited pull (pull_real: "was the marked defender really pulled out of position?")
    off_spot_m   how far the defender ends from where he would have been (his expected spot, start offset carried;
                 scoring needs DRAG_MIN_DEV)
    growth_m     how much further from his spot than when the movement began (scoring needs DEV_GROWTH_MIN)
    own_move_m   how far he moved beyond his own team's shift (scoring needs DRAG_MIN_DISP)
    abs_move_m   how far he actually moved on the pitch (review set 16, R04: a defender who stands still while his
                 team shifts looks "moved" relative to his team)
    runner_share of the frames from the movement's start to its end, the share where the pull is put on this
                 runner (the dotted line: core.attribute_pull, runner against the player on the ball) rather than
                 on the ball, "didn't track back" or nobody (sets 14 and 16: the line moves to another player later)
  Pull measures are checked against pull_real and against dragged_correct ("was it this movement that pulled
  him?", from every per-defender set).

  For each movement (run_real: "is this a real run or carry, not following the play?")
    rel_move_m   how far he moved beyond his team's shift (scoring needs ABNORMAL_MIN_M to credit anything)
    ahead_m      how far he got ahead of his team in his own direction (scoring needs ABNORMAL_AHEAD_M)
    distance_m, speed, and whether SkillCorner tagged it as a run

For each measure: the median for the reviewer's "yes" and "no" answers, and for a range of floors, how many of each it would
remove and how much of what the model credits (credited pulls, credited movements). A good floor removes most "no" and few "yes".

    python scripts/dev/check_pull_and_run.py          # a few minutes (every match's tracking is loaded once)
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
warnings.filterwarnings("ignore")

PULL_FLOORS = {"off_spot_m": [1.5, 2, 3, 4, 5, 6], "growth_m": [1, 2, 3, 4], "own_move_m": [1.5, 2, 3, 4, 5],
               "abs_move_m": [1, 2, 3, 4, 6], "runner_share": [0.3, 0.5, 0.6, 0.7, 0.8]}
SHARE_STEP = 3   # frames between the checks of who the line points to (runner_share)
RUN_FLOORS = {"rel_move_m": [3, 4, 5, 6, 8], "ahead_m": [2, 3, 4, 5, 6], "distance_m": [5, 8, 10, 15],
              "speed": [2.5, 3, 3.5, 4]}


def ids(v):
    import re
    if isinstance(v, str):
        return [int(x) for x in re.findall(r"\d+", re.sub(r"np\.\w+\(", "", v))]
    return [int(x) for x in (v if v is not None and not (isinstance(v, float) and np.isnan(v)) else [])]


def measures(core, ctx, run):
    """The pull sizes of every defender in this movement's dragged_ids, and the movement's own run measures, at the
    end of the movement (as score_run computes them)."""
    trk = ctx.trk
    a, e = int(run.idx_start), int(run.idx_end)
    jj = np.flatnonzero(trk.player_ids == run.player_id)
    if not len(jj):
        return {}, {}
    j = int(jj[0])
    st = core.frame_state(trk, e, run.team_id)
    dfn, P = st["dfn"], st["pos"]
    s = st["sign"]
    P0 = trk.pos[a] * s
    gk = lambda k: ctx.role.get(trk.player_ids[k]) == "GK"  # noqa: E731

    def shift_without(cols, k):
        ok = [c for c in cols if not gk(c) and c != k and not np.isnan(P0[c, 0]) and not np.isnan(P[c, 0])]
        return (P[ok].mean(0) - P0[ok].mean(0)) if ok else np.zeros(2)

    rel_run = (P[j] - P0[j]) - shift_without(st["att"], j)
    own = P[j] - P0[j]
    run_m = dict(rel_move_m=float(np.linalg.norm(rel_run)),
                 ahead_m=float(rel_run @ own / (np.linalg.norm(own) + 1e-9)))
    pulls = {}
    dr = ids(run.dragged_ids)
    if dr:
        E_shape = ctx.expected(dfn, "out", st["ball"], trk.phase[e], P)
        E = core.on_pitch(E_shape + core.start_offset(ctx, dfn, a, run.team_id))
        st0 = core.frame_state(trk, a, run.team_id)
        E0 = ctx.expected(dfn, "out", st0["ball"], trk.phase[a], P0)
        for d in dr:
            kk = np.flatnonzero(trk.player_ids[dfn] == d)
            if not len(kk):
                continue
            i, k = int(kk[0]), int(dfn[int(kk[0])])
            dev0 = float(np.linalg.norm(P0[k] - E0[i]))
            hits = n = 0
            for f in range(a + core.ATTR_MIN_FRAMES, e + 1, SHARE_STEP):
                stf = core.frame_state(trk, f, run.team_id)
                car = core.ball_carrier(stf, trk)
                car_col = None if car is None or car == int(run.player_id) else \
                    int(np.flatnonzero(trk.player_ids == car)[0])
                _, kind = core.attribute_pull(ctx, run.team_id, k, [j], a, f, car_col)
                hits, n = hits + (kind == "pulled"), n + 1
            pulls[d] = dict(off_spot_m=float(np.linalg.norm(P[k] - E[i])),
                            growth_m=float(np.linalg.norm(P[k] - E_shape[i]) - dev0),
                            own_move_m=float(np.linalg.norm((P[k] - P0[k]) - shift_without(dfn, k))),
                            abs_move_m=float(np.linalg.norm(P[k] - P0[k])),
                            runner_share=hits / n if n else np.nan)
    return pulls, run_m


def reviewed(core):
    out = []
    for d in sorted((Path(core.OUT_DIR).parent / "reviews").glob("*")):
        c, a = d / "cases.csv", d / "answers.csv"
        if not (c.exists() and a.exists()):
            continue
        A = pd.read_csv(a, dtype=str).fillna("")
        C = pd.read_csv(c)
        per_defender = "defender_id" in C and "dragged_correct" in A
        if not ({"run_real", "pull_real"} & set(A.columns)) and not per_defender:
            continue
        if "pipeline_version" in C and (C.pipeline_version.astype(str) != str(core.PIPELINE_VERSION)).any():
            continue
        X = C.merge(A, on="case_id")
        X["set"] = d.name
        for col in ("run_real", "pull_real", "dragged_correct"):
            X[col] = X[col].str.strip().str.lower().str[:1] if col in X else ""
        out.append(X)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def table(df, col, answer, floors, pool, bad="n", unit="the pool"):
    """Floors: of the reviewer's yes / no answers, how many fall below (would be removed), and of the pool."""
    D = df[df[answer].isin(["y", "n"])]
    y, n = D[D[answer] == "y"][col].dropna(), D[D[answer] == bad][col].dropna()
    lines = [f"  {col}: median {y.median():.1f} for yes ({len(y)}), {n.median():.1f} for no ({len(n)}); "
             f"pool median {pool[col].median():.1f}"]
    for f in floors:
        lines.append(f"    under {f:>4}: removes {int((y < f).sum()):>3} of {len(y)} yes, {int((n < f).sum()):>3} of "
                     f"{len(n)} no; {float((pool[col] < f).mean()):6.1%} of {unit}")
    return lines


def main():
    from spacecreation import loader
    core = loader.init(ROOT, verbose=False)
    V = reviewed(core)
    if not len(V):
        sys.exit("No checklist-2 review answers from this pipeline version yet.")
    R = core.RUNS
    cache = loader.ContextCache(size=1)
    pool_pull, pool_run, rows_p, rows_r = [], [], [], []
    want = set(V.run_index.astype(int))
    credited = R[R.dragged_ids.map(lambda v: len(ids(v)) > 0)]
    for m in sorted(R.match_id.unique()):
        ctx = cache.get(int(m))
        sub = R[(R.match_id == m) & (R.index.isin(credited.index) | R.index.isin(want))]
        for run in sub.itertuples():
            pulls, rm = measures(core, ctx, run)
            if not rm:
                continue
            base = dict(run_index=run.Index, distance_m=float(run.distance), speed=float(run.speed_avg),
                        sk_run=float(getattr(run, "sk_iou", 0) or 0) > 0, credited=bool(pulls), **rm)
            pool_run.append(base)
            for d, pm in pulls.items():
                pool_pull.append(dict(run_index=run.Index, defender_id=d, **pm))
        print(f"  match {m}: {len(sub)} movements measured", flush=True)
    PR, PP = pd.DataFrame(pool_run), pd.DataFrame(pool_pull)

    print(f"\nPipeline {core.PIPELINE_VERSION}: {len(V)} reviewed cases with answers to use.\n")
    Vp = V.merge(PP, on=["run_index", "defender_id"], how="inner") if "defender_id" in V else V.iloc[0:0]
    print("PULL SIZE: credited pulls, against \"was the marked defender really pulled out of position?\"")
    for col, fl in PULL_FLOORS.items():
        print("\n".join(table(Vp, col, "pull_real", fl, PP, unit="credited pulls")))
    print("\nPULL SIZE against \"was it this movement that pulled him?\" (every per-defender set)")
    for col, fl in PULL_FLOORS.items():
        print("\n".join(table(Vp, col, "dragged_correct", fl, PP, unit="credited pulls")))
    print(f"  (pool: {len(PP):,} credited pulls; removing a movement's only pull removes its credit)")

    Vr = V.merge(PR, on="run_index", how="inner")
    print("\nRUN TEST: every reviewed movement, against \"is this a real run or carry?\"")
    for col, fl in RUN_FLOORS.items():
        print("\n".join(table(Vr, col, "run_real", fl, PR[PR.credited], unit="credited movements")))
    D = Vr[Vr.run_real.isin(["y", "n"])]
    for lab, g in D.groupby("run_real"):
        print(f"  SkillCorner tagged it as a run: {g.sk_run.mean():.0%} of the reviewer's {'yes' if lab == 'y' else 'no'} "
              f"answers ({len(g)})")
    print(f"  (credited movements: {int(PR.credited.sum()):,}; SkillCorner tagged {PR[PR.credited].sk_run.mean():.0%})")
    cr = D[D.credited]
    if len(cr):
        print(f"  Credited movements only: {int((cr.run_real == 'n').sum())} of {len(cr)} answered not a real run")


if __name__ == "__main__":
    main()
