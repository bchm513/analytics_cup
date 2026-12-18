"""The model against two simpler pull detectors, scored on the final blind review's 264 random draws.

Every random draw in the final review carries a reviewer verdict on the movement: did it really pull a defender out of
position? Credited cases: yes if every marked defender was really pulled (`pull_real`) or the movement pulled one the
model doesn't count (`missed_defender`). Uncredited cases: yes if it pulled one the model missed (`missed_defender`).
That makes the 264 movements a labelled test set, and any pull detector can be scored on it.

The detectors (each says yes/no per movement):

    model         the frozen model, as the reviewer saw it (credited or not)
    follow        simple rule, no expected spots: a non-keeper defender for whom the runner was the nearest attacker
                  for at least FOLLOW_SHARE of the window, and who moved at least FOLLOW_M metres in the runner's
                  direction of travel (raw movement, no correction for the team's shift)
    role_spot     the full pipeline (core.score_run) with each defender's expected spot replaced by his role's
                  average spot (the 23.3 m baseline in RESULTS.md), fitted leaving the match out
    block_spot    printed only: the same with the team-block baseline (team centre + the role's average offset, 7.1 m)

FOLLOW_SHARE and FOLLOW_M are fixed here, before the run, and are not tuned on the review.

The review drew credited and uncredited movements in set numbers, not in proportion to the pool, so each case is
weighted by (pool size / cases drawn) for its group; rates are those weighted rates, with 95% intervals from a
bootstrap within each group. Unweighted counts are printed too.

    python scripts/compare_detectors.py                       # the review set with random draws of both kinds
    python scripts/compare_detectors.py --set review_2026-12-... --no-figure

Writes data/outputs/detector_comparison_cases.csv (one row per case: label and each detector's call),
data/outputs/detector_comparison.csv (the rates) and docs/img/validation_compare.png, and prints everything.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from spacecreation import core, loader, review  # noqa: E402

FOLLOW_SHARE = 0.4      # runner is his nearest attacker for at least this share of the window
FOLLOW_M = 3.0          # and he moved at least this far in the runner's direction of travel
N_BOOT = 2000
INK, MUTED, TEAL, GREY, LIGHT = "#1f2a24", "#4f5c55", "#0f8a6f", "#7d8781", "#c3cac5"
DETECTORS = [("model", "This model"), ("role_spot", "Same model, role-average spot"),
             ("follow", "Simple rule: defender followed the runner")]
MODEL_ONLY = [  # docs/FINAL_REVIEW.md, 140 random credited cases: rows only this model has an answer for
    ("Pulled by this attacker", 112, 140),
    ("No other pulled defender missed", 134, 140),
    ("Space drawn where it opened", 129, 140),
    ("Suggested teammate sensible", 138, 140),
]


# ---- the review set and its labels ----------------------------------------------------------------------------------
def pick_set(name):
    sets = review.list_sets(core)
    if name:
        if name not in sets:
            sys.exit(f"Review set {name} not found. Sets: {', '.join(sets)}")
        return name
    best = None
    for s in sets:
        c = review.cases(core, s)
        if "stratum" not in c:
            continue
        n = c.stratum.isin(["random credited", "random not credited"]).sum()
        if (c.stratum == "random not credited").any() and (best is None or n > best[1]):
            best = (s, n)
    if best is None:
        sys.exit("No review set with random credited and uncredited draws. Pass --set.")
    return best[0]


def labelled_cases(name):
    C = review.cases(core, name)
    A = review.answers(core, name)
    M = C.merge(A, on="case_id", how="left")
    M = M[M.stratum.isin(["random credited", "random not credited"])].copy()
    M["credited"] = M.stratum.eq("random credited")
    pr, md = M.pull_real.fillna("").str.lower(), M.missed_defender.fillna("").str.lower()
    M["label"] = np.where(M.credited, (pr == "y") | (md == "y"), md == "y")
    # unknown: credited, rejected, but with several marked defenders (some may still have been pulled)
    M["ambiguous"] = M.credited & (pr == "n") & (md != "y") & (M.n_dragged.fillna(0) > 1)
    M["answered"] = np.where(M.credited, pr.isin(["y", "n"]), md.isin(["y", "n"]))
    return M[M.answered]


def pool_sizes():
    """Credited and uncredited movements in the pool the review draws from (review.new_set's filters)."""
    R = core.RUNS
    R = R[R.kind.isin(["off_ball", "carry"])]
    if getattr(core, "STAND_OUT_ONLY", False) and "abnormal" in R:
        R = R[R.abnormal.fillna(True).astype(bool)]
    R = R[loader.long_enough(R)]
    for col in ("set_piece", "corner"):
        if col in R:
            R = R[~R[col].fillna(False).astype(bool)]
            break
    if "poss_spell_s" in R:
        R = R[~(R.poss_spell_s < 3.0)]
    det = R.runner_detected.fillna(1) if "runner_detected" in R else pd.Series(1.0, index=R.index)
    good = R[det >= 0.5]
    cred = good[(good.n_dragged > 0) & (good.created_opp_half > review.MIN_SPACE)]
    return len(cred), int((good.n_dragged == 0).sum()), len(R)


# ---- the baselines --------------------------------------------------------------------------------------------------
def baseline_tables(cache):
    EX = pd.read_pickle(cache)["expected"]
    return EX


def patched_expected(ctx, EX, kind):
    """ctx.expected with defenders' ("out") spots from a baseline fitted leaving this match out."""
    orig = type(ctx).expected.__get__(ctx)
    tr = EX[EX.match_id != ctx.trk.match_id]
    tr = tr if len(tr) else EX
    avg = tr.groupby("role")[["x", "y", "ox", "oy"]].mean()
    overall = tr[["x", "y", "ox", "oy"]].mean()
    trk = ctx.trk
    outfield = np.array([ctx.role.get(p) != "GK" for p in trk.player_ids])

    def f(cols, state, ball, phase, pos):
        if state != "out":
            return orig(cols, state, ball, phase, pos)
        cols = list(cols)
        out = np.full((len(cols), 2), np.nan)
        on = ~np.isnan(pos[:, 0])
        for k, j in enumerate(cols):
            r = ctx.role.get(trk.player_ids[j])
            a = avg.loc[r] if r in avg.index else overall
            if kind == "role":
                out[k] = [a.x, a.y]
            else:
                mates = np.flatnonzero(on & (trk.team_ids == trk.team_ids[j]) & outfield
                                       & (np.arange(len(trk.team_ids)) != j))
                if len(mates):
                    out[k] = pos[mates].mean(0) + [a.ox, a.oy]
        return out
    return f


def score_with(ctx, run, fn):
    ctx.expected = fn
    try:
        return core.score_run(ctx, run)
    finally:
        del ctx.__dict__["expected"]


def follow_rule(ctx, run):
    """Defenders who followed the runner: he was their nearest attacker for FOLLOW_SHARE of the window and they
    moved FOLLOW_M in his direction of travel. No expected spots, no correction for the team's shift."""
    trk = ctx.trk
    a, e = int(run.idx_start), int(run.idx_end)
    j = int(np.flatnonzero(trk.player_ids == run.player_id)[0])
    st = core.frame_state(trk, e, run.team_id)
    s, att = st["sign"], st["att"]
    if j not in att:
        return []
    dfn = np.array([k for k in st["dfn"] if ctx.role.get(trk.player_ids[k]) != "GK"], int)
    if not len(dfn):
        return []
    A = trk.pos[a:e + 1][:, att] * s
    D = trk.pos[a:e + 1][:, dfn] * s
    dist = np.linalg.norm(D[:, :, None, :] - A[:, None, :, :], axis=-1)
    nearest = np.nanargmin(np.where(np.isnan(dist), np.inf, dist), axis=2)
    share = (nearest == int(np.flatnonzero(att == j)[0])).mean(0)
    rd = (trk.pos[e, j] - trk.pos[a, j]) * s
    if np.isnan(rd).any() or np.linalg.norm(rd) < 1e-6:
        return []
    u = rd / np.linalg.norm(rd)
    follow = np.nan_to_num(((trk.pos[e, dfn] - trk.pos[a, dfn]) * s) @ u, nan=0.0)
    return list(trk.player_ids[dfn][(share >= FOLLOW_SHARE) & (follow >= FOLLOW_M)])


# ---- rates ----------------------------------------------------------------------------------------------------------
def rates(df, col, w):
    m, l = df[col].astype(bool).values, df.label.astype(bool).values
    def r(num, den):
        d = (w * den).sum()
        return (w * num).sum() / d if d > 0 else np.nan
    return dict(precision=r(m & l, m), npv=r(~m & ~l, ~m), recall=r(m & l, l), flag_rate=r(m, np.ones_like(m)))


def boot(df, col, wmap, rng):
    groups = [g for _, g in df.groupby("credited")]
    out = []
    for _ in range(N_BOOT):
        b = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        out.append(rates(b, col, b.credited.map(wmap).values))
    B = pd.DataFrame(out)
    return B.quantile(0.025), B.quantile(0.975)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, c - h, c + h


# ---- figure ---------------------------------------------------------------------------------------------------------
def figure(T, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    rows = [("precision", "Says the movement pulled a\ndefender: my blind review agrees"),
            ("recall", "Finds the pulls my\nblind review saw"),
            ("npv", "Says it pulled nobody:\nmy blind review agrees")]
    colors = {"model": TEAL, "role_spot": GREY, "follow": LIGHT}
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    y, ticks, labels, h = 0.0, [], [], 0.26
    for metric, lab in rows:
        centre = y - h
        for k, (det, name) in enumerate(DETECTORS):
            r = T[(T.detector == det)].iloc[0]
            yi = y - k * h
            leg = f"{name} (flags {100 * r['flag_rate']:.0f}% of movements)"
            ax.barh(yi, 100 * r[metric], height=h * 0.86, color=colors[det], label=leg if metric == "precision" else None)
            ax.plot([100 * r[metric + "_lo"], 100 * r[metric + "_hi"]], [yi, yi], color=INK, lw=1)
            ax.text(101.5, yi, f"{100 * r[metric]:.0f}%", va="center", fontsize=8.5,
                    fontweight="bold" if det == "model" else None, color=INK)
        ticks.append(centre)
        labels.append(lab)
        if metric == "recall":           # the trade-off behind this row, noted on the chart (not in the README text)
            top, bot = y + h * 0.6, y - 2 * h - h * 0.6
            ax.axhspan(bot - 0.58, top, xmin=0, xmax=1, color="#f9dca4", alpha=0.35, zorder=0, lw=0)
            m, f = T[T.detector == "model"].iloc[0], T[T.detector == "follow"].iloc[0]
            ax.text(0.8, bot - 0.06,
                    f"Trade-off: the model credits only {100 * m.flag_rate:.0f}% of movements, so it misses some real\n"
                    f"pulls (mostly a second defender) in exchange for credits that hold up. The simple rule\n"
                    f"finds more by flagging {100 * f.flag_rate:.0f}% of movements, and is right "
                    f"{100 * f.precision:.0f}% of the time. Pool-wide estimate.",
                    fontsize=7.6, color=MUTED, style="italic", va="top")
            y -= 0.58
        y -= 3 * h + 0.35
    ax.axhline(y + 0.12, color=LIGHT, lw=1)
    ax.text(0, y + 0.02, "Only this model draws space and suggests a runner:", fontsize=8.5, color=MUTED, va="top")
    y -= 0.3
    for lab, k, n in MODEL_ONLY:
        p, lo, hi = wilson(k, n)
        ax.barh(y, 100 * p, height=h * 0.86, color=TEAL)
        ax.plot([100 * lo, 100 * hi], [y, y], color=INK, lw=1)
        ax.text(101.5, y, f"{100 * p:.0f}%", va="center", fontsize=8.5, fontweight="bold", color=INK)
        ticks.append(y)
        labels.append(lab)
        y -= h + 0.08
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Judged right in my blind review, 264 random movements (weighted to the pool; 95% interval)", fontsize=9)
    ax.set_title("Blind review: this model against simpler pull detectors", loc="left", fontweight="bold", pad=58)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"Wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help="final review set in data/reviews/ (default: the one with the most "
                                                "random credited + uncredited draws)")
    ap.add_argument("--cache", default=str(ROOT / "data" / "outputs" / "validation_pass_v_final.pkl"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "img" / "validation_compare.png"))
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    loader.STARTUP_CACHE = False
    loader.init(ROOT, verbose=False)
    if not Path(a.cache).exists():
        sys.exit(f"{a.cache} not found (run notebooks/02_validation.ipynb Section 2.2 first, or pass --cache)")
    EX = baseline_tables(a.cache)

    name = pick_set(a.set)
    M = labelled_cases(name)
    n_c, n_u = int(M.credited.sum()), int((~M.credited).sum())
    p_c, p_u, p_all = pool_sizes()
    print(f"Review set {name}: {n_c} random credited, {n_u} random uncredited cases with an answer")
    print(f"Pool now: {p_c:,} credited, {p_u:,} uncredited ({p_all:,} drawable incl. patchy tracking; "
          f"FINAL_REVIEW.md says 3,089)")
    print(f"Labels: really pulled someone in {int(M[M.credited].label.sum())} of {n_c} credited and "
          f"{int(M[~M.credited].label.sum())} of {n_u} uncredited; {int(M.ambiguous.sum())} credited cases are "
          f"ambiguous (rejected, several marked defenders)")
    print(f"Simple rule settings (fixed before the run): FOLLOW_SHARE={FOLLOW_SHARE}, FOLLOW_M={FOLLOW_M}")

    rows, missing, t0 = [], 0, time.time()
    cache = loader.ContextCache(size=1)
    M = M.sort_values("match_id")
    for n, (mid, g) in enumerate(M.groupby("match_id"), 1):
        ctx = cache.get(int(mid))
        f_role, f_block = patched_expected(ctx, EX, "role"), patched_expected(ctx, EX, "block")
        for case in g.itertuples():
            idx = review.run_index(core, pd.Series(case._asdict()))
            if idx is None:
                missing += 1
                continue
            run = next(core.RUNS.loc[[idx]].itertuples())
            base = core.score_run(ctx, run)
            rows.append(dict(case_id=case.case_id, match_id=int(mid), kind=case.kind, credited=case.credited,
                             label=case.label, ambiguous=case.ambiguous, model=case.credited,
                             model_rescored=base["n_dragged"] > 0,
                             role_spot=score_with(ctx, run, f_role)["n_dragged"] > 0,
                             block_spot=score_with(ctx, run, f_block)["n_dragged"] > 0,
                             follow=len(follow_rule(ctx, run)) > 0))
        print(f"match {n} of {M.match_id.nunique()} ({mid}): {len(g)} cases, {time.time() - t0:.0f} s", flush=True)
    D = pd.DataFrame(rows)
    out_dir = ROOT / "data" / "outputs"
    D.to_csv(out_dir / "detector_comparison_cases.csv", index=False)
    if missing:
        print(f"WARNING: {missing} cases not found in the current results (skipped)")
    agree = (D.model == D.model_rescored).mean()
    print(f"Rescored model agrees with the reviewed call in {100 * agree:.1f}% of cases"
          + ("" if agree == 1 else " (check: the results may have changed since the review)"))

    wmap = {True: p_c / max(int(D.credited.sum()), 1), False: p_u / max(int((~D.credited).sum()), 1)}
    rng = np.random.default_rng(7)
    out = []
    for sub_name, sub in (("all", D), ("no ambiguous", D[~D.ambiguous])):
        for det in ("model", "role_spot", "block_spot", "follow"):
            r = rates(sub, det, sub.credited.map(wmap).values)
            lo, hi = boot(sub, det, wmap, rng)
            m, l = sub[det].astype(bool), sub.label.astype(bool)
            out.append(dict(cases=sub_name, detector=det, **r, **{k + "_lo": lo[k] for k in r},
                            **{k + "_hi": hi[k] for k in r},
                            says_yes=int(m.sum()), yes_right=int((m & l).sum()),
                            says_no=int((~m).sum()), no_right=int((~m & ~l).sum())))
    T = pd.DataFrame(out)
    T.to_csv(out_dir / "detector_comparison.csv", index=False)

    pct = lambda v: f"{100 * v:5.1f}%"
    print("\nWeighted to the pool (95% bootstrap interval); counts are raw cases")
    for sub_name in ("all", "no ambiguous"):
        print(f"\n[{sub_name} cases]")
        print(f"{'detector':12} {'says pulled: right':>30} {'finds real pulls':>26} {'says nobody: right':>30} "
              f"{'flags':>7}")
        for r in T[T.cases == sub_name].itertuples():
            print(f"{r.detector:12} {pct(r.precision)} ({pct(r.precision_lo)}–{pct(r.precision_hi)}) "
                  f"{r.yes_right:>3}/{r.says_yes:<3}  {pct(r.recall)} ({pct(r.recall_lo)}–{pct(r.recall_hi)})  "
                  f"{pct(r.npv)} ({pct(r.npv_lo)}–{pct(r.npv_hi)}) {r.no_right:>3}/{r.says_no:<3} "
                  f"{pct(r.flag_rate)}")
    print("\nBy kind (raw cases, all): says pulled right / says nobody right")
    for kind, g in D.groupby("kind"):
        parts = []
        for det in ("model", "role_spot", "follow"):
            m, l = g[det].astype(bool), g.label.astype(bool)
            parts.append(f"{det} {int((m & l).sum())}/{int(m.sum())}, {int((~m & ~l).sum())}/{int((~m).sum())}")
        print(f"  {kind}: " + "; ".join(parts))
    if not a.no_figure:
        figure(T[T.cases == "all"], Path(a.out))


if __name__ == "__main__":
    main()
