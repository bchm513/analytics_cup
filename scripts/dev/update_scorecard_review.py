"""Write the final review's numbers into the validation scorecard's review row, without rerunning 02_validation.

The scorecard saved before 2026-12-15 says "pending final review" in its last row. Notebook 02 now writes the final
review's rates (from docs/FINAL_REVIEW.md) itself; this updates scorecards already saved.

    python scripts/dev/update_scorecard_review.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "outputs"
ROW = dict(check="Review by eye agrees with the model",
           result="credited pulls: defender really pulled 79% (71–85%), right attacker 80% (73–86%), space right 92%, "
                  "suggestion sensible 99%; uncredited: missed a real pull 9% (5–15%)",
           comparison="310 movements graded with the model on screen; rates from the 264 random ones "
                      "(140 credited, 124 not); docs/FINAL_REVIEW.md",
           shows="A person watching the play agrees")

for p in sorted(OUT.glob("validation_scorecard*.csv")):
    S = pd.read_csv(p, dtype=str, keep_default_na=False)
    hit = S.check.str.contains("review", case=False) & S.check.str.contains("agrees", case=False)
    if hit.any():
        for k, v in ROW.items():
            if k in S:
                S.loc[hit, k] = v
    else:
        S = pd.concat([S, pd.DataFrame([{k: ROW.get(k, "") for k in S.columns}])], ignore_index=True)
    S.to_csv(p, index=False, encoding="utf-8")
    print(f"Updated {p.relative_to(ROOT)}")
