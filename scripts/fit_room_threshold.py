"""Fit ROOM_MIN_M2: how much free room a suggested spot needs before the pass into it is realistic.

Review set 7 found suggestions into openings so small that a pass there wasn't realistic, even when the pass itself
would likely arrive. "Room" is the receiver's own free part of the opened space around a spot (core.free_room with his
margin: one connected patch inside the opened space's outermost contour that his team controls, with no defender
within DEF_CLEAR_M, within ROOM_R_MAX_M, each square meter counted by his chance of getting there before any defender;
review set 12: the team-wide version gave two runners into the same spot the same room). For every credited movement whose team's next pass went into the space it opened, this script
measures the room at the pass's target at the moment it was played, and whether the passing team still had the ball
ROOM_KEEP_S after it arrived (completed and kept). The threshold is the room below which those
passes mostly fail (the kept rate, smoothed to rise with room, is under ROOM_TARGET = 50%). Players rarely pass into
very tight spots, so if real passes never mostly fail, it falls back to the room below which they keep the ball
ROOM_DROP (10 points) less often than passes with plenty of room (the roomier half); the report says which was used.

    python scripts/fit_room_threshold.py            # all matches; a few minutes
    python scripts/fit_room_threshold.py --quick    # the two quick matches (a check)

Writes data/outputs/room_threshold.json (loaded automatically by the dashboard and notebooks) and
room_threshold_report.md. Suggestions only: nothing is rescored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# One below the logical core count: joblib then skips counting physical cores, which fails harmlessly on Windows
# but prints a traceback
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")   # harmless on Windows

BINS = [0, 10, 20, 30, 40, 50, 60, 80, 100, 150, 250, 500]


MIN_PASSES = 100           # fewer than this and the threshold isn't fitted (the default in core.py stays)
PASS_AFTER_END_S = 2.0     # a pass up to this long after the movement ends still counts as using its space


def collect(core, loader, min_space):
    """One row per credited movement whose team's next pass went into the space it opened: the receiver's own room at
    the pass's target (core.free_room with his margin over the defenders, from the movement's scene at the moment of
    the pass) and whether the ball was kept."""
    R = core.RUNS
    R = R[R.kind.isin(["off_ball", "carry"]) & (R.n_dragged > 0) & (R.created_opp_half.fillna(0) > min_space)]
    if "set_piece" in R:
        R = R[~R.set_piece.fillna(False).astype(bool)]
    P = core.PASSES
    cache = loader.ContextCache(size=1)
    rows, mids = [], sorted(R.match_id.unique())
    for n, mid in enumerate(mids, 1):
        t, n0 = time.time(), len(rows)
        ctx = cache.get(int(mid))
        trk, g = ctx.trk, ctx.grid
        keep_n = int(round(core.ROOM_KEEP_S * core.FPS))
        Pm = P[P.match_id == mid]
        for run in R[R.match_id == mid].itertuples():
            f1 = int(run.frame_end) + int(PASS_AFTER_END_S * core.FPS)
            p = Pm[(Pm.team_id == run.team_id) & Pm.frame_pass.between(int(run.frame_start), f1)]
            if not len(p):
                continue
            r = p.sort_values("frame_pass").iloc[0]
            i = trk.idx(int(r.frame_pass))
            if i < 0 or pd.isna(r.target_x):
                continue
            sc = core.run_scene(ctx, run, i, with_created=True)
            opened = np.clip(sc["created"], 0, None) * ctx.value_grid
            spot = np.array([r.target_x, r.target_y], float)
            near = np.linalg.norm(g.points - spot, axis=1) <= core.ROOM_REACH_M
            if opened.max() <= 0 or opened[near].max() < core.ROOM_FRAC * opened.max():
                continue                                   # the pass didn't go into the opened space
            dfn = [k for k in sc["dfn"] if not np.isnan(sc["P"][k, 0])]
            d_def = np.linalg.norm(g.points[:, None] - sc["P"][dfn][None], axis=-1).min(1)
            rc = np.flatnonzero(trk.player_ids == int(r.target_id)) if pd.notna(r.target_id) else []
            if not len(rc) or np.isnan(sc["P"][rc[0], 0]):
                continue                                   # the receiver's own room needs the receiver
            margin = core.receiver_margin(sc["P"], sc["V"], int(rc[0]), dfn, g.points)
            room = core.free_room(g, sc["pc"], spot, d_def, opened, margin=margin)
            j = trk.idx(int(r.frame_rec)) if pd.notna(r.frame_rec) else -1
            later = min(j + keep_n, len(trk.frames) - 1) if j >= 0 else -1
            kept = bool(r.completed) and later >= 0 and int(trk.poss_team[later]) == int(run.team_id)
            rows.append(dict(match_id=int(mid), run_index=int(run.Index), room_m2=room,
                             completed=bool(r.completed), kept=kept))
        print(f"  {n}/{len(mids)} match {mid}: {len(rows) - n0} passes into opened space ({time.time() - t:.0f}s)",
              flush=True)
    return pd.DataFrame(rows)


def suggestion_rooms(core, loader, min_space, n=400, seed=0):
    """Room at the top suggestion, at the space peak, for a sample of credited movements (as the dashboard draws it),
    so the report can say how many suggestions the threshold would call tight."""
    R = core.RUNS
    R = R[R.kind.isin(["off_ball", "carry"]) & (R.n_dragged > 0) & (R.created_opp_half.fillna(0) > min_space)]
    if "set_piece" in R:
        R = R[~R.set_piece.fillna(False).astype(bool)]
    R = R.sample(min(n, len(R)), random_state=seed).sort_values("match_id")
    cache, out = loader.ContextCache(size=1), []
    opts = dict(core_frac=core.SUGGEST_CORE_FRAC, free_floor=core.SUGGEST_FREE_FLOOR, pockets=True, offside=True,
                exclude_carrier=True, center_target=True)
    for run in R.itertuples():
        ctx = cache.get(int(run.match_id))
        pk, _ = core.space_peak(ctx, run)
        sc = core.run_scene(ctx, run, pk, with_created=True)
        b = core.find_beneficiary(ctx, run, pk, sc["created"], **opts)
        if b is not None and not b["lead_m"]:
            out.append(b["room_m2"])
    return np.array(out)


KEEP_GRID = [0, 4, 10, 15, 25, 35, 45, 60, 80, 100, 125, 150, 200, 250]


def keep_curve(D):
    """The kept rate by room, smoothed to rise with room (isotonic), at KEEP_GRID: core.keep_chance uses it to weigh
    how much a pass into a spot is worth (the pass's chance x this)."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(D.room_m2, D.kept.astype(float))
    return [float(x) for x in KEEP_GRID], [round(float(y), 3) for y in iso.predict(KEEP_GRID)]


def threshold(D, target, drop):
    """(room, rule): the smallest room at which the kept rate (isotonic in room) reaches `target`; if it never falls
    below `target` at all, the smallest room at which it is within `drop` of the rate for the roomier half of passes.
    Room comes in whole grid cells (about 4 m²), so a threshold under one cell means "no free room at all"."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(D.room_m2, D.kept.astype(float))
    grid = np.arange(0, 301, 2.0)
    fit = iso.predict(grid)
    above = np.flatnonzero(fit >= target)
    if len(above) and above[0] > 0:                 # passes do mostly fail below some room
        thr = float(grid[above[0]])
        return thr, f"kept rate under {target:.0%}"
    ref = float(D.kept[D.room_m2 >= D.room_m2.median()].mean())
    ok = np.flatnonzero(fit >= ref - drop)
    thr = float(grid[ok[0]]) if len(ok) else float(grid[-1])
    return thr, (f"real passes never mostly fail, so: kept rate more than {drop * 100:.0f} points below the "
                 f"{ref:.0%} of passes with plenty of room")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        os.environ["SPACECREATION_QUICK"] = "1"
    from spacecreation import loader, review
    core = loader.init(ROOT, verbose=False)
    print("Measuring room at the target of every pass into space a credited movement opened...", flush=True)
    D = collect(core, loader, review.MIN_SPACE)
    if len(D) < MIN_PASSES:
        sys.exit(f"Only {len(D)} such passes: too few to fit a threshold (keeping ROOM_MIN_M2 = {core.ROOM_MIN_M2}).")
    thr, rule = threshold(D, core.ROOM_TARGET, core.ROOM_DROP)
    kx, ky = keep_curve(D)

    print("Checking room at a sample of the dashboard's suggestions...", flush=True)
    S = suggestion_rooms(core, loader, review.MIN_SPACE)
    tight_share = float((S < thr).mean()) if len(S) else float("nan")
    D["bin"] = pd.cut(D.room_m2, BINS, right=False)
    tab = D.groupby("bin", observed=True).agg(passes=("kept", "size"), completed=("completed", "mean"),
                                              kept=("kept", "mean"))
    share_below = float((D.room_m2 < thr).mean())
    lines = [f"# Room threshold ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Room = free part of the opened space around a pass's target (inside its outermost contour, attacking "
             f"pitch control >= {core.ROOM_PC}, no defender within {core.DEF_CLEAR_M:.0f} m, one connected patch within "
             f"{core.ROOM_R_MAX_M:.0f} m), each square meter counted by the receiver's chance of getting there before any "
             f"defender (his own room), measured when the pass was played. Kept = completed and the passing team "
             f"still had the ball {core.ROOM_KEEP_S:.0f} s after it arrived. {len(D):,} passes into space a credited "
             f"movement opened, from {D.match_id.nunique()} matches; "
             f"{D.kept.mean():.0%} kept overall.", "",
             (f"**ROOM_MIN_M2 = {thr:.0f} m²**, i.e. no free room at all next to the spot: there, {rule}"
              if thr < 4.5 else f"**ROOM_MIN_M2 = {thr:.0f} m²**: below this, {rule}") + " (the kept rate is smoothed to rise with room). " +
             f"{share_below:.0%} of these real passes had less room than that, and {tight_share:.0%} of a sample of "
             f"{len(S)} suggestions (top runner at the space peak, lead passes aside) would be called tight. "
             f"Room at those suggestions: median {np.median(S) if len(S) else float('nan'):.0f} m², "
             f"{(S == 0).mean() if len(S) else float('nan'):.0%} with no free opened space next to the spot.", "",
             "| room (m²) | passes | completed | kept |", "|---|---|---|---|"]
    for b, r in tab.iterrows():
        lines.append(f"| {int(b.left)}–{int(b.right)} | {int(r.passes):,} | {r.completed:.0%} | {r.kept:.0%} |")
    lines += ["", "Keep chance used to weigh suggestions (smoothed): " +
              ", ".join(f"{x:.0f} m² {y:.0%}" for x, y in zip(kx, ky))]
    report = "\n".join(lines)
    print("\n" + report)

    out = core.OUT_DIR
    json.dump(dict(room_min_m2=thr, rule=rule, keep_x=kx, keep_y=ky, target=core.ROOM_TARGET, keep_s=core.ROOM_KEEP_S, room_pc=core.ROOM_PC,
                   r_max_m=core.ROOM_R_MAX_M, passes=int(len(D)), kept_rate=float(D.kept.mean()),
                   share_below=share_below, suggestions_tight=tight_share, fitted=time.strftime("%Y-%m-%d %H:%M")),
              open(out / "room_threshold.json", "w"), indent=1)
    (out / "room_threshold_report.md").write_text(report + "\n", encoding="utf-8")
    D.to_csv(out / "room_by_pass.csv", index=False)
    print(f"\nSaved {out / 'room_threshold.json'} (restart the dashboard to use it).")


if __name__ == "__main__":
    main()
