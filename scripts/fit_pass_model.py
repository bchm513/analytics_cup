"""Fit the pass-success model the dashboard uses to judge how easy a suggested pass is.

SkillCorner's Dynamic Events list every passing option a player on the ball had, each with SkillCorner's own
xpass_completion (their estimate that a pass to that teammate would work). That covers the passes NOT played as well
as the ones that were, which is what a suggestion needs. This script measures the same tracking features the
dashboard computes for any spot (core.pass_risk: pass length, how close defenders get to its path and to the spot,
the passer's and receiver's turns, the receiver's distance, time and speed toward the spot, pressure on the passer,
the ball-versus-runner timing, width and xThreat gain, ...) at every listed option, and fits a model from those features to SkillCorner's
xpass. Because it only needs the features, it can then score any spot on the pitch, not just the options SkillCorner
listed.

It is checked against what actually happened: for every real pass, the model (trained on the OTHER matches) predicts
its chance of success, compared with whether it was completed, alongside SkillCorner's own xpass for the same pass
and the earlier hand-made stand-in.

    python scripts/fit_pass_model.py              # all matches; a few minutes
    python scripts/fit_pass_model.py --quick      # the two quick matches (a check, not a model to keep)
    python scripts/fit_pass_model.py --per-match 800

Writes data/outputs/pass_model.pkl (loaded automatically by the dashboard and notebooks), pass_model_report.md and
figures/pass_model/calibration.png. Viewing and suggestions only: nothing is rescored.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import warnings

# One below the logical core count: joblib then skips counting physical cores, which fails harmlessly on Windows
# but prints a traceback
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
# Harmless on Windows: joblib can't count physical cores (it falls back to logical ones) and prints a traceback
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spacecreation import loader  # noqa: E402

# monotone where football says so: longer passes, defenders nearer the path or the spot, more turning -> harder
MONO = {"pass_m": -1, "lane_margin": 1, "spot_margin": 1, "lane_defenders": -1, "passer_turn_deg": -1,
        "turn_deg": -1, "near_def_spot": 1, "near_def_ball": 0, "forward": 0, "lateral": 0, "spot_x": 0,
        "line_dist": 1, "def_near_spot": -1, "def_near_line": -1, "recv_speed": 0,
        # 2026-12-09: farther and later is harder, running toward it is easier, a pressed passer is worse off
        "recv_dist": -1, "t_run": -1, "recv_closing": 1, "timing": 0, "def_closing_ball": -1, "spot_wide": 0,
        "xt_gain": 0, "reach": 1, "reach_gap": 1, "xt_gap": 0}
# the features before 2026-12-09, refitted alongside for the report's before/after comparison
OLD_FEATURES = ["pass_m", "lane_margin", "spot_margin", "lane_defenders", "passer_turn_deg", "turn_deg",
                "near_def_spot", "near_def_ball", "forward", "lateral", "spot_x", "line_dist", "def_near_spot",
                "def_near_line", "recv_speed"]


def col_of(trk, pid):
    k = np.flatnonzero(trk.player_ids == pid)
    return int(k[0]) if len(k) else None


def features_at(core, ctx, i, team_id, receiver, passer):
    """core.pass_risk's features for a pass from `passer` to where `receiver` is at frame index i (None if missing)."""
    trk = ctx.trk
    st = core.frame_state(trk, i, int(team_id))
    P, V, ball = st["pos"], st["vel"], st["ball"]
    r, p = col_of(trk, receiver), col_of(trk, passer)
    if r is None or np.isnan(P[r]).any() or np.isnan(ball).any():
        return None
    p = p if p is not None and not np.isnan(P[p]).any() else None
    return core.pass_risk(P, V, st["dfn"], ball, r, P[r], p, value_fn=core.value_at(ctx))


def collect(core, per_match, seed=0):
    rng = np.random.default_rng(seed)
    cache = loader.ContextCache(size=1)
    opts, passes = [], []
    for n, m in enumerate(core.match_ids, 1):
        t0 = time.time()
        ctx = cache.get(int(m))
        trk = ctx.trk
        ev = core.load_events(int(m))
        po = ev[(ev.event_type == "passing_option") & ev.xpass_completion.notna() & ev.player_in_possession_id.notna()]
        if per_match and len(po) > per_match:     # whole moments, so each option keeps the others it's compared with
            ids = po.associated_player_possession_event_id.astype(str).unique()
            rng.shuffle(ids)
            take, n_ = set(), 0
            for g in ids:
                if n_ >= per_match:
                    break
                take.add(g)
                n_ += int((po.associated_player_possession_event_id.astype(str) == g).sum())
            po = po[po.associated_player_possession_event_id.astype(str).isin(take)]
        for r in po.itertuples():
            i = trk.idx(int(r.frame_start))
            if i < 0:
                continue
            rk = features_at(core, ctx, i, r.team_id, int(r.player_id), int(r.player_in_possession_id))
            if rk is None:
                continue
            opts.append(dict(rk["features"], match_id=int(m), y=float(r.xpass_completion), stand_in=rk["p_success"],
                             targeted=bool(r.targeted), poss=str(r.associated_player_possession_event_id),
                             receiver=int(r.player_id)))
        P = core.PASSES[core.PASSES.match_id == m]
        for r in P.itertuples():
            if pd.isna(r.target_id) or pd.isna(r.frame_pass):
                continue
            i = trk.idx(int(r.frame_pass))
            if i < 0:
                continue
            rk = features_at(core, ctx, i, r.team_id, int(r.target_id), int(r.player_id))
            if rk is None:
                continue
            passes.append(dict(rk["features"], match_id=int(m), completed=bool(r.completed), stand_in=rk["p_success"],
                               poss=str(r.event_id), receiver=int(r.target_id)))
        print(f"  {n}/{len(core.match_ids)} match {m}: {len(po)} options, {len(P)} passes ({time.time() - t0:.0f}s)",
              flush=True)
    return pd.DataFrame(opts), pd.DataFrame(passes)


def make_model(features):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                         l2_regularization=1.0, monotonic_cst=[MONO.get(f, 0) for f in features],
                                         random_state=0)


def make_choice_model(features):
    """How often a player picks an option like this one (SkillCorner's `targeted` flag on its passing options)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, monotonic_cst=[MONO.get(f, 0) for f in features],
                                          random_state=0)


def fit_choice(O, F, k):
    """The 'played' model: fitted to which of SkillCorner's passing options was the one played, cross-fitted by match
    (for the report and the calibration), then refitted on everything. Returns (model, calibrator, report rows)."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold
    y = O.targeted.astype(int).to_numpy()
    oof = np.full(len(O), np.nan)
    groups = O.match_id.to_numpy()
    for tr, te in GroupKFold(n_splits=k).split(O, groups=groups):
        m = make_choice_model(F).fit(O[F].iloc[tr], y[tr])
        oof[te] = m.predict_proba(O[F].iloc[te])[:, 1]
    cal = loader.SmoothCalibrator().fit(oof, y)          # smooth: no staircase of identical percentages
    p = cal.predict(oof)
    model = make_choice_model(F).fit(O[F], y)
    bins = pd.cut(p, [0, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 1.0])
    tab = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).agg(options=("y", "size"), predicted=("p", "mean"),
                                                                        played=("y", "mean"))
    return model, cal, dict(auc=auc(y, oof), base=float(y.mean()), table=tab, p=p, y=y)


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y, bool), np.asarray(p, float)
    ok = ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and 0 < y[ok].mean() < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="the two quick matches only")
    ap.add_argument("--per-match", type=int, default=0, help="at most this many passing options per match (0 = all)")
    a = ap.parse_args()

    if a.quick:
        os.environ["SPACECREATION_QUICK"] = "1"
    core = loader.init(ROOT, verbose=False)
    core.PASS_MODEL = None                       # features only; the stand-in is reported for comparison
    F = core.PASS_FEATURES
    print(f"Collecting features from {len(core.match_ids)} matches...")
    O, PS = collect(core, a.per_match)
    print(f"{len(O):,} passing options, {len(PS):,} real passes")

    # ---- leave-matches-out: every prediction comes from a model that never saw that match
    from sklearn.model_selection import GroupKFold
    groups = O.match_id.to_numpy()
    k = min(5, len(np.unique(groups)))
    O["pred"] = np.nan
    PS["pred"] = np.nan
    PS["pred_old"] = np.nan
    O["pred_old"] = np.nan
    for tr, te in GroupKFold(n_splits=k).split(O, groups=groups):
        mdl = make_model(F).fit(O.iloc[tr][F], O.iloc[tr].y.clip(0, 1))
        old = make_model(OLD_FEATURES).fit(O.iloc[tr][OLD_FEATURES], O.iloc[tr].y.clip(0, 1))
        O.loc[O.index[te], "pred"] = mdl.predict(O.iloc[te][F])
        O.loc[O.index[te], "pred_old"] = old.predict(O.iloc[te][OLD_FEATURES])
        test_matches = set(O.iloc[te].match_id)
        sel = PS.match_id.isin(test_matches)
        if sel.any():
            PS.loc[sel, "pred"] = mdl.predict(PS.loc[sel, F])
            PS.loc[sel, "pred_old"] = old.predict(PS.loc[sel, OLD_FEATURES])
    O["pred"] = O.pred.clip(0.01, 0.99)
    PS["pred"] = PS.pred.clip(0.01, 0.99)
    PS["pred_old"] = PS.pred_old.clip(0.01, 0.99)

    # ---- each option against the passer's other options at that moment (the played model's comparison): its
    # held-out reach (the trees' raw output, as core.pass_reach_raw gives the dashboard) and xThreat gain, minus the
    # best of the others listed for the same possession
    def minus_best_other(v, g):
        v = pd.Series(np.asarray(v, float), index=O.index)
        top = v.groupby(g).transform("max")
        n_top = v.eq(top).groupby(g).transform("sum")
        second = v.where(~v.eq(top)).groupby(g).transform("max")
        best_other = np.where(v.eq(top) & (n_top == 1), second, top)
        size = v.groupby(g).transform("size")
        return np.where(size > 1, v - best_other, np.nan)
    O["reach"] = O.pred
    O["reach_gap"] = minus_best_other(O.pred, O.poss)
    O["xt_gap"] = minus_best_other(O.xt_gain, O.poss)
    CF = F + list(core.CHOICE_EXTRA)

    # SkillCorner's own xpass for each real pass (the targeted option for that receiver in that possession)
    sk = O[O.targeted].drop_duplicates(["poss", "receiver"]).set_index(["poss", "receiver"]).y
    PS["skillcorner"] = [sk.get((p, r), np.nan) for p, r in zip(PS.poss, PS.receiver)]

    # ---- calibrate to real outcomes: SkillCorner's estimates run a little high on hard passes, so the trees' output is
    # mapped onto what actually happened (isotonic: keeps the order, fixes the scale). Cross-fitted by match, so the
    # calibrated numbers below are also out of sample.
    from sklearn.isotonic import IsotonicRegression

    def calibrator():          # smooth (logistic on the log-odds); isotonic is kept below only for comparison
        return loader.SmoothCalibrator()

    def iso_calibrator():
        return IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")

    PS["pred_raw"] = PS.pred
    PS["pred"] = np.nan
    PS["pred_iso"] = np.nan
    pm = PS.match_id.to_numpy()
    for tr, te in GroupKFold(n_splits=min(5, len(np.unique(pm)))).split(PS, groups=pm):
        cal_k = calibrator().fit(PS.pred_raw.iloc[tr], PS.completed.astype(int).iloc[tr])
        iso_k = iso_calibrator().fit(PS.pred_raw.iloc[tr], PS.completed.iloc[tr].astype(float))
        PS.loc[PS.index[te], "pred_iso"] = iso_k.predict(PS.pred_raw.iloc[te])
        PS.loc[PS.index[te], "pred"] = cal_k.predict(PS.pred_raw.iloc[te])

    mae = float((O.pred - O.y).abs().mean())
    r2 = float(1 - ((O.pred - O.y) ** 2).sum() / ((O.y - O.y.mean()) ** 2).sum())
    rows = [("This model, calibrated (held-out matches)", auc(PS.completed, PS.pred),
             float(((PS.pred - PS.completed) ** 2).mean())),
            ("  (with the earlier isotonic calibration)", auc(PS.completed, PS.pred_iso),
             float(((PS.pred_iso - PS.completed) ** 2).mean())),
            ("This model before calibration", auc(PS.completed, PS.pred_raw),
             float(((PS.pred_raw - PS.completed) ** 2).mean())),
            ("  (before calibration, the features before 2026-12-09)", auc(PS.completed, PS.pred_old),
             float(((PS.pred_old - PS.completed) ** 2).mean())),
            ("SkillCorner xpass (same passes)", auc(PS.completed, PS.skillcorner),
             float(((PS.skillcorner - PS.completed) ** 2).mean())),
            ("Earlier stand-in (lane x spot)", auc(PS.completed, PS.stand_in),
             float(((PS.stand_in - PS.completed) ** 2).mean()))]
    bins = pd.cut(PS.pred, [0, 0.5, 0.65, 0.75, 0.85, 0.95, 1.0])
    cal = PS.groupby(bins, observed=True).agg(passes=("completed", "size"), predicted=("pred", "mean"),
                                              completed=("completed", "mean"))
    thr = pd.DataFrame([dict(threshold=t, share_below=float((PS.pred < t).mean()),
                             completed_below=float(PS.completed[PS.pred < t].mean()) if (PS.pred < t).any() else np.nan,
                             completed_above=float(PS.completed[PS.pred >= t].mean()) if (PS.pred >= t).any() else np.nan)
                        for t in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85)])

    # ---- the "played" model: how often a pass like this is the one a player chooses (review set 9)
    print("Fitting the played model...", flush=True)
    choice, choice_cal, CH = fit_choice(O, CF, k)
    _, _, CH_old = fit_choice(O, OLD_FEATURES, k)          # the same model on the old features, for comparison
    # the completion of options played, by how rarely a pass like that is played (are rare ones harder?)
    O["played_p"] = CH["p"]

    # ---- the model to keep: all matches
    model = make_model(F).fit(O[F], O.y.clip(0, 1))
    final_cal = calibrator().fit(PS.pred_raw, PS.completed.astype(int))
    old_cal = calibrator().fit(PS.pred_old, PS.completed.astype(int))

    # ---- do the numbers tell runners apart? Pairs of options at the same moment whose shown percentage (one decimal)
    # is the same, with the old features and the new
    def same_shown(v):
        d = pd.DataFrame({"g": O.poss.to_numpy(), "v": np.round(np.asarray(v, float) * 1000)})
        pairs = d.groupby("g").size().map(lambda n: n * (n - 1) / 2).sum()
        same = d.groupby(["g", "v"]).size().map(lambda n: n * (n - 1) / 2).sum()
        return float(same / pairs) if pairs else float("nan"), int(pairs)
    ties = [("Similar passes reach him", same_shown(old_cal.predict(O.pred_old.clip(0.01, 0.99))),
             same_shown(final_cal.predict(O.pred))),
            ("Similar passes are attempted", same_shown(CH_old["p"]), same_shown(CH["p"]))]
    out = core.OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(model=model, calibrator=final_cal, choice_model=choice, choice_calibrator=choice_cal,
                choice_auc=CH["auc"], features=F, choice_features=CF, matches=len(core.match_ids), options=len(O), passes=len(PS),
                quick=a.quick, auc=rows[0][1], mae_vs_skillcorner=mae, fitted=time.strftime("%Y-%m-%d %H:%M"))
    with open(out / "pass_model.pkl", "wb") as fh:
        pickle.dump(meta, fh)

    md = [f"# Pass-success model ({meta['fitted']})", "",
          f"Fitted to SkillCorner's xpass_completion on {len(O):,} passing options from {len(core.match_ids)} matches "
          f"(gradient-boosted trees, monotone in pass length, path and spot margins and turning), then calibrated to "
          f"real outcomes. Checked on {len(PS):,} real passes, each predicted by a model (and calibration) that never "
          f"saw its match.", "",
          f"Agreement with SkillCorner's xpass on held-out matches: mean absolute difference {mae:.3f}, R² {r2:.2f}.", "",
          "| On real passes | AUC (completed or not) | Brier score (lower is better) |", "|---|---|---|"]
    md += [f"| {n} | {v:.3f} | {b:.3f} |" for n, v, b in rows]
    md += ["", "Telling runners apart: pairs of options at the same moment whose shown percentage (one decimal) is "
           f"identical, out of {ties[0][1][1]:,} pairs (held-out matches):", "",
           "| number | features before 2026-12-09 | now |", "|---|---|---|"]
    md += [f"| {n} | {o[0]:.1%} | {w[0]:.1%} |" for n, o, w in ties]
    md += ["", "Calibration on real passes (held-out):", "", "| predicted | passes | mean predicted | completed |",
           "|---|---|---|---|"]
    md += [f"| {i} | {int(r.passes)} | {r.predicted:.2f} | {r.completed:.2f} |" for i, r in cal.iterrows()]
    md += ["", "Choosing `PASS_OPEN_P` (suggestions below it are contested):", "",
           "| threshold | real passes below | completed below | completed above |", "|---|---|---|---|"]
    md += [f"| {r.threshold:.2f} | {r.share_below:.0%} | {r.completed_below:.0%} | {r.completed_above:.0%} |"
           for r in thr.itertuples()]
    md += ["", "## Played model", "",
           f"How often a player picks an option like this: fitted to which of SkillCorner's {len(O):,} passing options "
           f"was the one played ({CH['base']:.1%} of options were), with the same features, cross-fitted by match "
           f"and calibrated, with this option's reach and xThreat gain against the best of the passer's other options. "
           f"AUC {CH['auc']:.3f} (held-out matches; {CH_old['auc']:.3f} with the features before 2026-12-09) at "
           f"telling the played option from the others"
           f"{'' if CH['auc'] >= core.CHOICE_MIN_AUC else f' (below {core.CHOICE_MIN_AUC}: shown in the dashboard, but it marks nothing as rarely tried)'}.", "",
           "| predicted played | options | mean predicted | played | SkillCorner xpass |", "|---|---|---|---|---|"]
    for iv, r in CH["table"].iterrows():
        xs = O.y[(O.played_p >= iv.left) & (O.played_p < iv.right)].mean()
        md.append(f"| {iv} | {int(r.options):,} | {r.predicted:.1%} | {r.played:.1%} | {xs:.1%} |")
    md += ["", "Choosing `PLAYED_MIN_P` (a suggestion that players rarely try reads as contested):", "",
           "| threshold | options below | played below | SkillCorner xpass below |", "|---|---|---|---|"]
    for t in (0.10, 0.15, 0.20, 0.25):
        b = O.played_p < t
        md.append(f"| {t:.2f} | {b.mean():.1%} | {O.targeted[b].mean():.1%} | {O.y[b].mean():.1%} |")
    (out / "pass_model_report.md").write_text("\n".join(md) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], color="#bbb", lw=1)
        ax.plot(cal.predicted, cal.completed, marker="o", color="#1f7a6a", label="this model")
        ax.set_xlabel("predicted chance of success")
        ax.set_ylabel("share of real passes completed")
        ax.set_title("Pass-success model, held-out matches")
        fd = core.FIG_DIR / "pass_model"
        fd.mkdir(parents=True, exist_ok=True)
        fig.savefig(fd / "calibration.png", dpi=150, bbox_inches="tight")
    except Exception as e:                                   # the figure is a nice-to-have
        print("calibration figure skipped:", e)

    print("\n".join(md))
    print(f"\nSaved {out / 'pass_model.pkl'} (restart the dashboard to use it).")


if __name__ == "__main__":
    main()
