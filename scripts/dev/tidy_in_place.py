"""Tidy this project folder in place: everything that isn't part of the clean project moves into _archive/<date>/
(ignored by git, so it leaves the repository but stays on your disk). Nothing is deleted.

    python scripts/dev/tidy_in_place.py            # dry run: shows what would move
    python scripts/dev/tidy_in_place.py --apply    # move it

Kept: the code (app/, src/, scripts/, examples/, tests/, the four numbered notebooks and notebooks/extras/), docs/, README.md, LICENSE.md,
requirements.txt, pyproject.toml, .gitignore, git and environment folders, data/ (minus results from older pipeline versions) and figures/ (generated,
ignored by git; holds your blind-review answers).
"""
import argparse
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

KEEP_TOP = {"app", "src", "scripts", "notebooks", "docs", "data", "figures", "examples", "tests", "README.md",
            "quick_results", "models", "requirements-quick.txt",
            "LICENSE.md", "requirements.txt", "pyproject.toml", ".gitignore", ".git", ".github", ".venv", "venv", ".vscode", "_archive"}
KEEP_IN = {
    "notebooks": {"01_pipeline.ipynb", "02_validation.ipynb", "03_skillcorner_runs.ipynb", "04_where_space_opens.ipynb",
                  "extras"},
    "notebooks/extras": {"exploration.ipynb", "defending.ipynb"},
    "app": {"dashboard.py", "splash_server.py", "showcase.csv", "assets"},
    "app/assets": {"space.js", "style.css", "splash.js"},
    "scripts": {"extract_core.py", "get_data.py", "run_all.py", "fit_pass_model.py", "fit_room_threshold.py",
                "score_usable.py", "add_gross_space.py", "export_quick_bundle.py", "export_showcase.py",
                "check_quick_bundle.py", "dev"},
    "scripts/dev": {"check_other_pulls.py", "check_pass_lane.py", "check_pull_and_run.py", "check_short_small.py",
                    "compare_versions.py", "count_examples.py", "count_keeper_kicks.py", "feature_importance.py",
                    "show_aerial.py", "tidy_in_place.py", "README.md"},
    "src": {"spacecreation"},
    "src/spacecreation": {"__init__.py", "core.py", "loader.py", "api.py", "review.py", "figures.py"},
    "examples": {"quickstart.py"},
    "tests": {"test_core.py", "conftest.py"},
    "docs": {"DEVELOPER_GUIDE.md", "METHODS.md", "RESULTS.md", "FINAL_REVIEW.md", "img"},
}
IGNORE = {"__pycache__", ".ipynb_checkpoints", ".DS_Store", "Thumbs.db"}


def version():
    p = ROOT / "src" / "spacecreation" / "core.py"
    m = re.search(r'^PIPELINE_VERSION = "([^"]+)"', p.read_text("utf-8"), re.M) if p.exists() else None
    return m.group(1) if m else None


def size(p):
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def plan():
    moves = []
    for p in sorted(ROOT.iterdir()):
        if p.name not in KEEP_TOP and p.name not in IGNORE:
            moves.append(p)
    for folder, keep in KEEP_IN.items():
        d = ROOT / folder
        if d.is_dir():
            moves += [p for p in sorted(d.iterdir()) if p.name not in keep and p.name not in IGNORE]
    v = version()
    outs = ROOT / "data" / "outputs"
    if v and outs.is_dir():                     # results from older pipeline versions
        for f in sorted(outs.iterdir()):
            m = re.match(r".*_(v\d+)(?:_f\d+)?\.(pkl|csv)$", f.name)
            if f.is_file() and m and m.group(1) != v:
                moves.append(f)
        if (outs / "runs_full.pkl").exists():   # older name for runs_enriched.pkl, no longer used
            moves.append(outs / "runs_full.pkl")
    return moves, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    moves, v = plan()
    dest = ROOT / "_archive" / date.today().isoformat()
    print(f"Pipeline version kept: {v}\n")
    if not moves:
        print("Nothing to archive: the folder is already clean.")
    else:
        print(("Moving" if a.apply else "Would move") + f" into {dest.relative_to(ROOT)}:")
        for p in moves:
            print(f"  {human(size(p)):>8}  {p.relative_to(ROOT)}{'/' if p.is_dir() else ''}")
    gi = ROOT / ".gitignore"
    if gi.exists() and "_archive/" not in gi.read_text("utf-8"):
        print("\nNote: add `_archive/` to .gitignore (the clean project's .gitignore already has it).")
    try:
        tracked = subprocess.run(["git", "ls-files", "data", "figures"], cwd=ROOT, capture_output=True, text=True).stdout
        if tracked.strip():
            print("\nGit is still tracking files under data/ or figures/. Untrack them (they stay on disk) with:\n"
                  "  git rm -r --cached data figures")
    except FileNotFoundError:
        pass
    if not a.apply:
        print("\nDry run only. Add --apply to move.")
        return
    for p in moves:
        target = dest / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(target))
    print(f"\nDone: {len(moves)} items moved to {dest.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
