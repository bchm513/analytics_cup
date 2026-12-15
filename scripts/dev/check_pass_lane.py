"""Does the pass model account for a defender standing between the passer and the receiver? (review set 9: R12, R13,
R30 felt harder than the chance shown, with players in the way.)

For every real pass, the features the dashboard computes (core.pass_risk) and the model's chance, grouped by how close
the nearest defender stands to the straight line of the pass. If the model sees blockers, its chance drops with the
distance and stays close to the completion rate in every group. It also answers "are these passes even tried": of
SkillCorner's passing options, how often one with a defender that close to the line was the one played.

    python scripts/dev/check_pass_lane.py            # all matches; a few minutes
    python scripts/dev/check_pass_lane.py --quick
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

BINS = [0, 1, 2, 3, 5, 8, 100]
MID = (0.15, 0.85)        # "between them": the middle of the pass, away from the passer and the receiver


def middle_blockers(core, loader):
    """Real passes with the distance of the nearest defender standing between passer and receiver (his projection on
    the pass in the MID part of it), the model's chance and the outcome."""
    cache, rows = loader.ContextCache(size=1), []
    for m in core.match_ids:
        ctx = cache.get(int(m))
        trk = ctx.trk
        P = core.PASSES[core.PASSES.match_id == m]
        for r in P.itertuples():
            if pd.isna(r.target_id) or pd.isna(r.frame_pass):
                continue
            i = trk.idx(int(r.frame_pass))
            if i < 0:
                continue
            st = core.frame_state(trk, i, int(r.team_id))
            pos, vel, ball = st["pos"], st["vel"], st["ball"]
            rc = np.flatnonzero(trk.player_ids == int(r.target_id))
            pc = np.flatnonzero(trk.player_ids == int(r.player_id))
            if not len(rc) or np.isnan(pos[rc[0]]).any() or np.isnan(ball).any():
                continue
            spot = pos[rc[0]]
            dfn = [k for k in st["dfn"] if not np.isnan(pos[k, 0])]
            seg = spot - ball
            L = float(np.linalg.norm(seg))
            if L < 5 or not dfn:
                continue
            D = pos[dfn]
            t = ((D - ball) @ seg) / (seg @ seg)
            mid = (t >= MID[0]) & (t <= MID[1])
            dline = np.linalg.norm(D - (ball + np.clip(t, 0, 1)[:, None] * seg), axis=1)
            d_mid = float(dline[mid].min()) if mid.any() else 30.0
            rk = core.pass_risk(pos, vel, st["dfn"], ball, int(rc[0]), spot,
                                int(pc[0]) if len(pc) and not np.isnan(pos[pc[0]]).any() else None)
            rows.append(dict(mid_dist=d_mid, pass_m=L, completed=bool(r.completed), model_p=rk["p_success"],
                             lane_defenders=rk["lane_defenders"]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        os.environ["SPACECREATION_QUICK"] = "1"
    from spacecreation import loader
    import fit_pass_model as F                       # reuses its feature collection (same features the model uses)
    core = loader.init(ROOT, verbose=False)
    if core.PASS_MODEL is None:
        sys.exit("No pass model yet: run scripts/fit_pass_model.py first.")
    M = middle_blockers(core, loader)
    M["bin"] = pd.cut(M.mid_dist, BINS, right=False)
    T = M.groupby("bin", observed=True).agg(passes=("completed", "size"), completed=("completed", "mean"),
                                             model=("model_p", "mean"), pass_m=("pass_m", "median"))
    print("\nReal passes by the nearest defender standing BETWEEN passer and receiver (distance to the line, m):\n")
    print(T.to_string(formatters={"completed": "{:.1%}".format, "model": "{:.1%}".format,
                                  "pass_m": "{:.1f}".format}))
    opts, passes = F.collect(core, per_match=0)
    feats = core.PASS_FEATURES
    passes["model_p"] = core.PASS_MODEL.predict(passes[feats])
    passes["bin"] = pd.cut(passes.line_dist, BINS, right=False)
    T = passes.groupby("bin", observed=True).agg(passes=("completed", "size"), completed=("completed", "mean"),
                                                  model=("model_p", "mean"),
                                                  defenders_in_lane=("lane_defenders", "mean"))
    print("\nReal passes by the nearest defender's distance to the line of the pass, ends included (m):\n")
    print(T.to_string(formatters={"completed": "{:.1%}".format, "model": "{:.1%}".format,
                                  "defenders_in_lane": "{:.2f}".format}))
    opts["bin"] = pd.cut(opts.line_dist, BINS, right=False)
    O = opts.groupby("bin", observed=True).agg(options=("targeted", "size"), played=("targeted", "mean"),
                                               skillcorner_xpass=("y", "mean"))
    print("\nSkillCorner's passing options by the same distance: how often that option was the one played\n")
    print(O.to_string(formatters={"played": "{:.1%}".format, "skillcorner_xpass": "{:.1%}".format}))
    close = passes.line_dist < 2
    print(f"\nPasses with a defender within 2 m of the line: {close.mean():.1%} of real passes; completed "
          f"{passes.completed[close].mean():.1%}, model {passes.model_p[close].mean():.1%}.")


if __name__ == "__main__":
    main()
