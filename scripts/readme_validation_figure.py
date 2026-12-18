"""The README's validation figure: (a) how far defenders sit from their expected spot, (b) the final blind review.

(a) Distance from the expected spot for defenders in normal play (no standout movement by the team in possession
    within 2 s), set against credited pulled defenders, with the two simpler baselines' medians marked. Read from the
    cached per-match validation pass that notebooks/02_validation.ipynb (Section 2.2) saves; the baselines are
    refitted here exactly as in Section 2.8 (leave-one-match-out role averages), so the numbers match RESULTS.md.
(b) The final blind review's rates over its 264 random draws (140 credited, 124 not), with 95% Wilson intervals.
    The counts are those in docs/FINAL_REVIEW.md, tallied from the review set's answers.

    python scripts/readme_validation_figure.py            # uses data/outputs/validation_pass_v_final.pkl

Writes docs/img/validation.png and prints the numbers drawn and a suggested caption.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, BLUE, RED, TEAL, GREY = "#1f2a24", "#4f5c55", "#2b6a94", "#c8394e", "#0f8a6f", "#9aa49e"

# docs/FINAL_REVIEW.md, random draws only: (label, right, cases)
REVIEW = [
    ("Movement is a real run or carry", 117, 140),
    ("Marked defender really pulled", 110, 140),
    ("Pulled by this attacker", 112, 140),
    ("Space drawn where it opened", 129, 140),
    ("Suggested teammate sensible", 138, 140),
    ("No pulled defender missed", 134, 140),
    ("Uncredited: really pulled nobody", 113, 124),
]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, c - h, c + h


def expected_errors(vpass):
    """Model error plus the two baselines, fitted leaving each match out (as in 02_validation.ipynb, Section 2.8)."""
    EX = vpass["expected"].copy()
    b1, b2 = np.zeros(len(EX)), np.zeros(len(EX))
    for mid in EX.match_id.unique():
        te = (EX.match_id == mid).values
        tr = EX[~te] if (~te).any() else EX
        avg = tr.groupby("role")[["x", "y", "ox", "oy"]].mean()
        sub = EX[te]
        a = avg.reindex(sub.role).fillna(tr[["x", "y", "ox", "oy"]].mean())
        b1[te] = np.hypot(sub.x.values - a.x.values, sub.y.values - a.y.values)
        b2[te] = np.hypot(sub.ox.values - a.ox.values, sub.oy.values - a.oy.values)
    EX["err_role_avg"], EX["err_block_avg"] = b1, b2
    EV = vpass["evals"]
    dd = EV.max_drag_dev.dropna() if "max_drag_dev" in EV else pd.Series(dtype=float)
    return EX, dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "outputs" / "validation_pass_v_final.pkl"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "img" / "validation.png"))
    a = ap.parse_args()
    cache = Path(a.cache)
    if not cache.exists():
        found = sorted((ROOT / "data" / "outputs").glob("validation_pass_*.pkl"))
        sys.exit(f"{cache} not found. Run notebooks/02_validation.ipynb first (Section 2.2), or pass --cache. "
                 f"Found: {', '.join(p.name for p in found) or 'none'}")
    EX, dd = expected_errors(pd.read_pickle(cache))
    m_model, m_block, m_role = EX.err_model.median(), EX.err_block_avg.median(), EX.err_role_avg.median()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(width_ratios=[1.05, 1]))

    bins = np.linspace(0, 25, 51)
    ax1.hist(EX.err_model.clip(upper=25), bins=bins, density=True, alpha=.7, color=BLUE,
             label=f"Defenders in normal play (median {m_model:.1f} m)")
    if len(dd):
        ax1.hist(dd.clip(upper=25), bins=bins, density=True, alpha=.6, color=RED,
                 label=f"Credited pulled defenders (median {dd.median():.1f} m)")
    top = ax1.get_ylim()[1]
    for v, lab in ((m_block, "team-block baseline"), (m_role, "role-average baseline")):
        if v <= 25:
            ax1.axvline(v, color=MUTED, ls="--", lw=1)
            ax1.text(v + .3, top * .97, f"{lab}\nmedian {v:.1f} m", color=MUTED, fontsize=8, va="top")
        else:
            ax1.annotate(f"{lab}: median {v:.1f} m →", xy=(25, top * .97), ha="right", va="top", color=MUTED, fontsize=8)
    ax1.set_xlim(0, 25)
    ax1.set_xlabel("Distance from expected spot (m; 25+ shown at 25)")
    ax1.set_yticks([])
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.8), fontsize=8.5)
    ax1.set_title("(a) Expected spots are a reliable reference", loc="left", fontweight="bold")

    y = np.arange(len(REVIEW))[::-1]
    for yi, (lab, k, n) in zip(y, REVIEW):
        p, lo, hi = wilson(k, n)
        c = GREY if lab.startswith("Uncredited") else TEAL
        ax2.barh(yi, 100 * p, color=c, height=.62)
        ax2.plot([100 * lo, 100 * hi], [yi, yi], color=INK, lw=1.2)
        ax2.text(101.5, yi, f"{100 * p:.0f}%", va="center", fontweight="bold", color=INK)
    ax2.set_yticks(y, [r[0] for r in REVIEW])
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Share judged right by eye (95% interval)")
    ax2.set_title("(b) Blind review: 264 random movements", loc="left", fontweight="bold")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor="white")

    print(f"Wrote {out}")
    print(f"(a) {len(EX):,} defender samples in normal play: median {m_model:.1f} m "
          f"({(EX.err_model <= 5).mean():.0%} within 5 m); team-block baseline {m_block:.1f} m, "
          f"role-average baseline {m_role:.1f} m; credited pulled defenders "
          + (f"median {dd.median():.1f} m (n = {len(dd):,})" if len(dd) else "not in this cache"))
    for lab, k, n in REVIEW:
        p, lo, hi = wilson(k, n)
        print(f"(b) {lab}: {k}/{n} = {100 * p:.1f}% ({100 * lo:.1f}–{100 * hi:.1f}%)")
    print("\nCaption: (a) In normal play defenders sit a median "
          f"{m_model:.1f} m from their expected spot; credited pulled defenders sit much further away. "
          "(b) Final blind review, 264 random movements graded by eye.")


if __name__ == "__main__":
    main()
