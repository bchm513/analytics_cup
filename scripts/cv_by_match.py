"""Cross-validation by match: the expected spot scored on each held-out match, against the two simpler baselines.

The expected spot is fitted leaving one match out, so every match is a held-out fold. This shows each fold on its
own: the median distance between defenders and their expected spot in normal play, for the model, the team-block
baseline (team center plus the role's average offset) and the role-average spot, all fitted without that match.
A model that only looked good on average would show folds where a baseline wins; the figure shows whether any do.

    python scripts/cv_by_match.py              # uses data/outputs/validation_pass_v_final.pkl

Writes docs/img/cv_by_match.png and data/outputs/cv_by_match.csv, and prints the table.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from readme_validation_figure import expected_errors  # noqa: E402  (same leave-one-match-out baselines)

INK, MUTED, TEAL, GREY, LIGHT = "#1f2a24", "#4f5c55", "#0f8a6f", "#7d8781", "#b9c1bb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "outputs" / "validation_pass_v_final.pkl"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "img" / "cv_by_match.png"))
    a = ap.parse_args()
    if not Path(a.cache).exists():
        sys.exit(f"{a.cache} not found (run notebooks/02_validation.ipynb Section 2.2 first, or pass --cache)")
    EX, _ = expected_errors(pd.read_pickle(a.cache))
    T = (EX.groupby("match_id")
         .agg(n=("err_model", "size"), model=("err_model", "median"),
              team_block=("err_block_avg", "median"), role_avg=("err_role_avg", "median"))
         .sort_values("model").reset_index())
    T.to_csv(ROOT / "data" / "outputs" / "cv_by_match.csv", index=False)
    print(T.round(2).to_string(index=False))
    wins_block = int((T.model < T.team_block).sum())
    wins_role = int((T.model < T.role_avg).sum())
    print(f"\nModel closer than the team-block baseline in {wins_block} of {len(T)} held-out matches, "
          f"and closer than the role average in {wins_role} of {len(T)}.")
    print(f"Model median per match: {T.model.min():.1f}–{T.model.max():.1f} m "
          f"(team block {T.team_block.min():.1f}–{T.team_block.max():.1f} m, "
          f"role average {T.role_avg.min():.1f}–{T.role_avg.max():.1f} m)")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    y = range(len(T))
    for i, r in T.iterrows():
        ax.plot([r.model, r.team_block], [i, i], color=LIGHT, lw=1.2, zorder=1)
    ax.scatter(T.role_avg, y, s=34, color=LIGHT, edgecolor=GREY, lw=0.8, label="Role-average spot", zorder=2)
    ax.scatter(T.team_block, y, s=38, color=GREY, label="Team-block baseline", zorder=3)
    ax.scatter(T.model, y, s=46, color=TEAL, label="This model", zorder=4)
    ax.set_yticks(list(y), [f"Match {i + 1}" for i in y], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Median distance from the expected spot in normal play (m), each match held out of the fit")
    ax.set_title(f"Cross-validation by match: closer than the team-block baseline in {wins_block} of {len(T)} matches",
                 loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.55, 0.5), fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e3e7e1", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
