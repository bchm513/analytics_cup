"""Which inputs matter most in the two pass models? (pass success: "similar passes reach him"; played: "similar passes
are attempted").

Permutation importance, held out by match: the models are refitted with every match but one group left out, and on the
left-out matches each input is shuffled in turn (5 times) to see how much worse the model gets. The drop is in AUC:
for pass success, at telling completed from failed real passes; for played, at telling the option played from the
others. A big drop means the model leans on that input. Nothing is saved to the models.

Two cautions when reading it: inputs that carry the same information (the lane inputs, say) share their importance,
so each can look small even when together they matter; and importance says how much the model uses an input, not
whether more of it helps or hurts (the monotone directions in fit_pass_model.MONO say that).

The other parts of the project are not learned from many inputs: the space model is rules (docs/METHODS.md lists them),
the expected spot depends only on where the ball is, and the keep-the-ball curve only on free room.

    python scripts/dev/feature_importance.py                  # all passing options (collecting takes a while)
    python scripts/dev/feature_importance.py --per-match 1500 # a quicker sample of whole moments
Writes data/outputs/feature_importance.csv and figures/feature_importance_<model>.png.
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
warnings.filterwarnings("ignore")

LABELS = {
    "pass_m": "Pass length", "lane_margin": "Defender's time to the pass's path", "spot_margin":
    "Receiver's lead over the quickest defender at the spot", "lane_defenders": "Defenders in the pass's path",
    "passer_turn_deg": "How far the passer must turn", "turn_deg": "How far the receiver must turn",
    "near_def_spot": "Nearest defender to the spot", "near_def_ball": "Nearest defender to the ball",
    "forward": "Forward distance of the pass", "lateral": "Sideways distance of the pass", "spot_x": "How far upfield",
    "line_dist": "Nearest defender to the pass's path", "def_near_spot": "Defenders near the spot",
    "def_near_line": "Defenders near the pass's path", "recv_speed": "Receiver's speed",
    "recv_dist": "Receiver's distance to the spot", "t_run": "Receiver's time to the spot",
    "recv_closing": "Receiver's speed toward the spot", "timing": "Ball or runner first (timing)",
    "def_closing_ball": "Pressure on the passer", "spot_wide": "How wide", "xt_gain": "xThreat gained",
    "reach": "Chance the pass arrives", "reach_gap": "Arrival chance vs. best other option",
    "xt_gap": "xThreat gain vs. best other option",
}


def perm(model, X, y, cols, score, repeats, rng):
    """AUC drop when each column is shuffled (mean and spread over `repeats`)."""
    base = score(y, model(X))
    out = {}
    for c in cols:
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            drops.append(base - score(y, model(Xp)))
        out[c] = (float(np.mean(drops)), float(np.std(drops)))
    return base, out


def chart(df, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.sort_values("drop")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.2), dpi=150)
    ax.barh(d.label, d["drop"], xerr=d["spread"], color="#2f6f9f", height=0.6,
            error_kw=dict(ecolor="#6b7a72", lw=1, capsize=2))
    ax.axvline(0, color="#6b7a72", lw=0.8)
    ax.set_xlabel("Drop in AUC when the input is shuffled (held-out matches)")
    ax.set_title(title, loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e3e8e5", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-match", type=int, default=0, help="at most this many passing options per match (0 = all)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        os.environ["SPACECREATION_QUICK"] = "1"
    import fit_pass_model as F_
    from sklearn.model_selection import GroupKFold
    from spacecreation import loader
    core = loader.init(ROOT, verbose=False)
    core.PASS_MODEL = None
    F = core.PASS_FEATURES
    print(f"Collecting features from {len(core.match_ids)} matches...", flush=True)
    O, PS = F_.collect(core, a.per_match)
    print(f"{len(O):,} passing options, {len(PS):,} real passes", flush=True)
    rng = np.random.default_rng(0)
    groups = O.match_id.to_numpy()
    k = min(5, len(np.unique(groups)))
    folds = list(GroupKFold(n_splits=k).split(O, groups=groups))

    # pass success: fitted to SkillCorner's estimate on the options, scored on held-out real passes
    O["pred"] = np.nan
    rows = {c: [] for c in F}
    for tr, te in folds:
        m = F_.make_model(F).fit(O.iloc[tr][F], O.iloc[tr].y.clip(0, 1))
        O.loc[O.index[te], "pred"] = m.predict(O.iloc[te][F])
        test = PS[PS.match_id.isin(set(O.iloc[te].match_id))]
        if len(test) < 50 or test.completed.nunique() < 2:
            continue
        _, imp = perm(lambda X: m.predict(X), test[F].reset_index(drop=True), test.completed.astype(int).to_numpy(),
                      F, F_.auc, a.repeats, rng)
        for c, (d, s) in imp.items():
            rows[c].append((d, s, len(test)))
    O["pred"] = O.pred.clip(0.01, 0.99)
    succ = pd.DataFrame([dict(model="pass success", feature=c, label=LABELS.get(c, c),
                              drop=np.average([r[0] for r in v], weights=[r[2] for r in v]),
                              spread=np.average([r[1] for r in v], weights=[r[2] for r in v])) for c, v in rows.items() if v])

    # played: the option played among SkillCorner's options, with the comparison inputs built as fit_pass_model does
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
    y = O.targeted.astype(int).to_numpy()
    rows = {c: [] for c in CF}
    for tr, te in folds:
        m = F_.make_choice_model(CF).fit(O[CF].iloc[tr], y[tr])
        _, imp = perm(lambda X: m.predict_proba(X)[:, 1], O[CF].iloc[te].reset_index(drop=True), y[te], CF, F_.auc,
                      a.repeats, rng)
        for c, (d, s) in imp.items():
            rows[c].append((d, s, len(te)))
    played = pd.DataFrame([dict(model="played", feature=c, label=LABELS.get(c, c),
                                drop=np.average([r[0] for r in v], weights=[r[2] for r in v]),
                                spread=np.average([r[1] for r in v], weights=[r[2] for r in v])) for c, v in rows.items()])

    out = pd.concat([succ, played], ignore_index=True)
    out.to_csv(core.OUT_DIR / "feature_importance.csv", index=False)
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    chart(succ, "Pass success: what the model leans on", figdir / "feature_importance_pass_success.png")
    chart(played, "Pass attempted: what the model leans on", figdir / "feature_importance_played.png")
    for name, d in (("PASS SUCCESS (AUC drop on real passes)", succ), ("PLAYED (AUC drop on options)", played)):
        print(f"\n{name}")
        for r in d.sort_values("drop", ascending=False).itertuples():
            print(f"  {r.drop:+.4f} ± {r.spread:.4f}  {r.label}")
    print(f"\nSaved {core.OUT_DIR / 'feature_importance.csv'} and figures/feature_importance_*.png")


if __name__ == "__main__":
    main()
