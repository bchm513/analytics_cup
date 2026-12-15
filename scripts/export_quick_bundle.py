"""Save the full run's results for the two quick matches into quick_results/ (kept in the repository), so the quick
view (python scripts/run_all.py --quick) opens the dashboard straight away, with the same results as the full run,
instead of rescoring the two matches with models learned from them alone.

    python scripts/export_quick_bundle.py        # after a full run (python scripts/run_all.py)

What goes in quick_results/ (scores and fitted models, no tracking; the tracking still comes from
scripts/get_data.py --quick):
    runs.pkl                 every scored movement of the two matches (data/outputs/runs_enriched.pkl, filtered)
    passes.csv               their passes (data/outputs/passes.csv, filtered)
    usable_space.csv         usable space per movement (scripts/score_usable.py), if present
    space_gross.csv          gross and lost space per credited movement (scripts/add_gross_space.py), if present
    validation_runs.pkl      the next-pass and passing-option checks (02_validation.ipynb), if present
    value_surface.pkl        the value surface fitted to all 20 matches' xThreat
    expected_positions.pkl   the expected-position model fitted on all 20 matches, cut down to what scoring these
                             two matches needs (the league-wide sums and the two matches' own part, so each is still
                             scored by the model of the other 19)
    manifest.json            pipeline version, package versions and sizes
    showcase_plays.json.gz   the showcase plays (app/showcase.csv), worked out ahead (scripts/export_showcase.py)
It also copies the pass model and the room threshold to models/.
"""
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spacecreation import core, loader  # noqa: E402

OUT = ROOT / "data" / "outputs"
CACHE = ROOT / "data" / "cache"
DEST = ROOT / loader.QUICK_BUNDLE_DIR
MATCHES = list(core.QUICK_MATCHES)


def load_pickle(path):
    with open(path, "rb") as fh:
        return loader._NotebookUnpickler(fh).load()


def plain(df):
    """Text columns as plain Python objects. pandas 3 stores text with pyarrow when it is installed, and a pickle of
    that needs pyarrow to load: a grader's install has no pyarrow."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c].dtype) and df[c].dtype != object:
            df[c] = df[c].astype(object)
    df.columns = pd.Index(list(df.columns), dtype=object)          # the column names too
    if pd.api.types.is_string_dtype(df.index.dtype) and df.index.dtype != object:
        df.index = df.index.astype(object)
    return df


def check_loads(path):
    """Fail now, not on a grader's machine, if a saved table needs pyarrow."""
    if b"pyarrow" in path.read_bytes():
        sys.exit(f"{path.name} still refers to pyarrow; a grader's install couldn't read it.")


def slim_ep(cached):
    """The expected-position model with only the league-wide sums and the quick matches' own sums."""
    ep = cached["ep"] if isinstance(cached, dict) else cached
    slim = core.ExpectedPositions.__new__(core.ExpectedPositions)
    slim.__dict__.update({k: v for k, v in ep.__dict__.items() if k not in ("stats", "total")})
    slim.total = dict(ep.total)
    slim.stats = {k: {m: v[m] for m in MATCHES if m in v} for k, v in ep.stats.items()}
    for k in slim.total:                       # predict() looks every key up in stats
        slim.stats.setdefault(k, {})
    out = dict(cached) if isinstance(cached, dict) else {}
    out["ep"] = slim
    out["bundle_matches"] = MATCHES
    return out


def main():
    runs_path = OUT / "runs_enriched.pkl" if (OUT / "runs_enriched.pkl").exists() else OUT / "runs_full.pkl"
    ep_path = CACHE / "expected_positions.pkl"
    for p in (runs_path, OUT / "passes.csv", ep_path):
        if not p.exists():
            sys.exit(f"Missing {p.relative_to(ROOT)}: run the full project first (python scripts/run_all.py).")
    DEST.mkdir(exist_ok=True)

    runs = load_pickle(runs_path)
    runs = runs[runs.match_id.isin(MATCHES)].copy()
    plain(runs).to_pickle(DEST / "runs.pkl")
    check_loads(DEST / "runs.pkl")
    passes = pd.read_csv(OUT / "passes.csv")
    passes[passes.match_id.isin(MATCHES)].to_csv(DEST / "passes.csv", index=False)
    usable = OUT / loader.USABLE_FILE
    if usable.exists():
        u = pd.read_csv(usable)
        u[u.run_index.isin(runs.index)].to_csv(DEST / loader.USABLE_FILE, index=False)
    gross = OUT / loader.GROSS_FILE
    if gross.exists():
        G = pd.read_csv(gross)
        G[G.run_index.isin(runs.index)].to_csv(DEST / loader.GROSS_FILE, index=False)
    val = OUT / "validation_runs.pkl"
    if val.exists():
        v = pd.read_pickle(val)
        plain(v[v.match_id.isin(MATCHES)] if "match_id" in v else v).to_pickle(DEST / "validation_runs.pkl")
        check_loads(DEST / "validation_runs.pkl")
    # the value surface is fitted from every loaded match's events, so take it from a full load
    loader.init(ROOT, verbose=False)
    with open(DEST / "value_surface.pkl", "wb") as fh:
        pickle.dump(core.value_surface, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(DEST / "expected_positions.pkl", "wb") as fh:
        pickle.dump(slim_ep(load_pickle(ep_path)), fh, protocol=pickle.HIGHEST_PROTOCOL)

    models = ROOT / loader.MODELS_DIR
    models.mkdir(exist_ok=True)
    for f in (loader.PASS_MODEL_FILE, "room_threshold.json"):
        if (OUT / f).exists():
            shutil.copy(OUT / f, models / f)

    import sklearn
    sizes = {f.name: round(f.stat().st_size / 1e6, 1) for f in sorted(DEST.glob("*")) if f.is_file()}
    (DEST / "manifest.json").write_text(json.dumps(dict(
        pipeline_version=core.PIPELINE_VERSION, matches=MATCHES, movements=int(len(runs)),
        numpy=np.__version__, pandas=pd.__version__, scikit_learn=sklearn.__version__, size_mb=sizes), indent=1))
    print(f"Saved {len(runs):,} movements of matches {MATCHES} to {DEST.relative_to(ROOT)} "
          f"({sum(sizes.values()):.1f} MB): " + ", ".join(f"{k} {v} MB" for k, v in sizes.items()))
    big = [k for k, v in sizes.items() if v > 95]
    if big:
        print(f"WARNING: {', '.join(big)} is over GitHub's 100 MB file limit.")
    # the showcase plays, worked out ahead so the quick view opens them at once (loads the dashboard: a minute or two)
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_showcase.py")], check=False)


if __name__ == "__main__":
    main()
