"""Does the quick view (quick_results/) show the same as the full run for the two quick matches? Loads both ways in
separate processes and compares every input the dashboard draws from, then the space a few movements create, frame
by frame, recomputed both ways.

    python scripts/check_quick_bundle.py              # from the project folder, in the environment of the full run
    python scripts/check_quick_bundle.py --runs 10    # check more movements (default 5)

Prints each check as same / DIFFERENT, with the size of the difference.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(n_runs):
    """Everything the dashboard draws from, for the two quick matches, as numbers that can be compared."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from spacecreation import core, loader
    loader.STARTUP_CACHE = False                       # read the files themselves, not a saved start-up state
    loader.init(ROOT, verbose=False)                   # full: every match, as the full dashboard loads them
    import pandas as pd
    import scipy
    import sklearn
    R = core.RUNS[core.RUNS.match_id.isin(core.QUICK_MATCHES)].sort_index()
    out = dict(
        versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        pipeline_version=core.PIPELINE_VERSION, out_dir=str(core.OUT_DIR.relative_to(ROOT)),
        quick_bundle=bool(getattr(core, "QUICK_BUNDLE", False)),
        pass_model=getattr(core, "PASS_MODEL_SOURCE", "?"), choice_auc=float(getattr(core, "CHOICE_AUC", float("nan"))),
        room_min_m2=float(core.ROOM_MIN_M2), room_keep_y=[float(v) for v in core.ROOM_KEEP_Y],
        n_runs=int(len(R)), n_credited=int((R.n_dragged > 0).sum()),
        created_opp_half=float(R.created_opp_half.fillna(0).sum()),
        usable_space=float(R.usable_space.fillna(0).sum()) if "usable_space" in R else None,
        value_surface=float(np.nansum(core.value_surface(np.array([[x, y] for x in range(-50, 51, 5)
                                                                   for y in range(-30, 31, 5)], float)))),
    )
    # the expected-position model: predictions for every key, ball spot and excluded match
    balls = np.array([[x, y] for x in range(-45, 46, 15) for y in range(-25, 26, 25)], float)
    preds = []
    for key in sorted(core.ep.total, key=str)[:400]:
        for m in core.QUICK_MATCHES:
            p, _ = core.ep.predict([key], balls, exclude_match=m)
            preds.append(np.nan_to_num(p, nan=0.0))
    out["ep_sum"] = float(np.sum(preds))
    # the space a few credited movements create, recomputed from tracking at their start, end and peak
    sample = R[R.n_dragged > 0].sort_values("created_opp_half", ascending=False).head(n_runs)
    cache = loader.ContextCache(size=2)
    scenes = {}
    for k, run in zip(sample.index, sample.itertuples()):
        ctx = cache.get(run.match_id)
        vals = []
        for i in (int(run.idx_start), int(run.idx_end)):
            sc = core.run_scene(ctx, run, i, with_created=True)
            vals.append(float(np.clip(sc["created"], 0, None).dot(ctx.value_grid)))
        scenes[str(k)] = vals
    out["scenes"] = scenes
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--dump", choices=["full", "quick"], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.dump:
        print("JSON" + json.dumps(fingerprint(a.runs)))
        return
    if not (ROOT / "quick_results" / "runs.pkl").exists():
        sys.exit("No quick_results/ yet: run python scripts/export_quick_bundle.py first.")
    res = {}
    for mode in ("full", "quick"):
        env = dict(os.environ)
        env.pop("SPACECREATION_QUICK_LOCAL", None)
        if mode == "quick":
            env["SPACECREATION_QUICK"] = "1"
        else:
            env.pop("SPACECREATION_QUICK", None)
        print(f"Loading the {mode} way…", flush=True)
        p = subprocess.run([sys.executable, __file__, "--dump", mode, "--runs", str(a.runs)], env=env,
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("JSON")]
        if not line:
            sys.exit(f"The {mode} load failed:\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
        res[mode] = json.loads(line[-1][4:])
    F, Q = res["full"], res["quick"]
    print(f"\nfull reads {F['out_dir']}, quick reads {Q['out_dir']} (quick_results used: {Q['quick_bundle']})")

    def show(name, f, q, tol=1e-6):
        if isinstance(f, (int, float)) and isinstance(q, (int, float)) and f is not None and q is not None:
            same = abs(f - q) <= tol * max(1.0, abs(f))
            print(f"{'same     ' if same else 'DIFFERENT'} {name}: full {f:.6g}, quick {q:.6g}")
        else:
            print(f"{'same     ' if f == q else 'DIFFERENT'} {name}: full {f}, quick {q}")
    for k in ("versions", "pipeline_version", "pass_model", "choice_auc", "room_min_m2", "room_keep_y", "n_runs",
              "n_credited", "created_opp_half", "usable_space", "value_surface", "ep_sum"):
        show(k, F.get(k), Q.get(k))
    for k in F["scenes"]:
        f, q = F["scenes"][k], Q["scenes"].get(k)
        show(f"movement {k}: space at start, end", f, q)


if __name__ == "__main__":
    main()
