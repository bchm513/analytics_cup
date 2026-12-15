"""Did a rescore change anything? Compares the saved per-match results of two pipeline versions
(data/outputs/results_<match>_<version>.pkl): the movements found, which defenders each is credited with, the space it
opened and the run test. Nothing is changed.

    python scripts/dev/compare_versions.py v11 v_final
    python scripts/dev/compare_versions.py v11 v_final --show     # also list every number that differs, and by how much
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

KEY = ["player_id", "kind", "frame_start"]
NUM = ["created_opp_half", "created", "n_dragged", "rel_move_m"]
FLAGS = ["abnormal"]


def ids(v):
    if isinstance(v, str):
        return tuple(sorted(int(x) for x in re.findall(r"\d+", re.sub(r"np\.\w+\(", "", v))))
    try:
        return tuple(sorted(int(x) for x in v))
    except TypeError:
        return ()


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    show = "--show" in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    a, b = args
    out = ROOT / "data" / "outputs"
    mids = sorted({int(m) for m in re.findall(rf"results_(\d+)_{re.escape(a)}\.pkl", " ".join(p.name for p in out.glob("*.pkl")))})
    if not mids:
        sys.exit(f"No results_*_{a}.pkl in {out}")
    tot = dict(a=0, b=0, both=0, drag=0, space=0, flag=0)
    for m in mids:
        pb = out / f"results_{m}_{b}.pkl"
        if not pb.exists():
            print(f"  match {m}: no {b} results yet")
            continue
        A, B = pd.read_pickle(out / f"results_{m}_{a}.pkl")["runs"], pd.read_pickle(pb)["runs"]
        J = A.merge(B, on=KEY, how="inner", suffixes=("_a", "_b"))
        drag = (J.dragged_ids_a.map(ids) != J.dragged_ids_b.map(ids)).sum() if "dragged_ids_a" in J else 0
        space = 0
        for c in NUM:
            if f"{c}_a" in J:
                va, vb = J[f"{c}_a"].astype(float), J[f"{c}_b"].astype(float)
                bad = ~np.isclose(va, vb, rtol=1e-6, atol=1e-9, equal_nan=True)
                space = max(space, int(bad.sum()))
                if show:
                    for r in J[bad].itertuples():
                        x, y = getattr(r, f"{c}_a"), getattr(r, f"{c}_b")
                        print(f"      {c}: player {r.player_id} frame {r.frame_start}: {x:.6g} → {y:.6g} "
                              f"(difference {abs(y - x):.2g})")
        flag = sum(int((J[f"{c}_a"].fillna(False) != J[f"{c}_b"].fillna(False)).sum()) for c in FLAGS if f"{c}_a" in J)
        print(f"  match {m}: {len(A):,} / {len(B):,} movements, {len(J):,} in both; credits differ {drag}, "
              f"numbers differ {space}, run test differs {flag}")
        for k, v in dict(a=len(A), b=len(B), both=len(J), drag=drag, space=space, flag=flag).items():
            tot[k] += int(v)
    print(f"\n{a} → {b}: {tot['a']:,} → {tot['b']:,} movements ({tot['both']:,} matched). Credited defenders differ in "
          f"{tot['drag']:,}, space or run numbers in {tot['space']:,}, the run test in {tot['flag']:,}.")
    if tot["a"] == tot["b"] == tot["both"] and not (tot["drag"] or tot["space"] or tot["flag"]):
        print("Identical: the rescore changed nothing in the movements, credits or space.")


if __name__ == "__main__":
    main()
