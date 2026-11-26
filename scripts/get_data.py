"""Download the competition data into data/opendata (run once, from the project folder).

    python scripts/get_data.py            # tracking, events and phases (SkillCorner open data, ~2 GB)
    python scripts/get_data.py --pose     # also the two body-pose matches from Hugging Face (~1.2 GB)

Needs git with Git LFS (https://git-lfs.com). Only SkillCorner's competition dataset is used: nothing else is
downloaded.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "opendata"
REPO = "https://github.com/SkillCorner/opendata.git"
POSE_REPO = "SkillCorner/opendata-bodypose"
POSE_MATCHES = (1925299, 1996435)


def run(cmd, cwd=None):
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def tracking_ok():
    files = sorted((DEST / "data" / "matches").glob("*/*_tracking_extrapolated.jsonl"))
    small = [f for f in files if f.stat().st_size < 1_000_000]
    return files, small


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", action="store_true", help="also download the two body-pose matches")
    a = ap.parse_args()

    if shutil.which("git") is None:
        sys.exit("git isn't installed: get it from https://git-scm.com, then rerun.")
    if not (DEST / ".git").exists():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", REPO, str(DEST)])
    run(["git", "lfs", "install"], cwd=DEST)
    run(["git", "lfs", "pull"], cwd=DEST)
    files, small = tracking_ok()
    print(f"{len(files)} tracking files; {len(small)} still LFS pointers" if files else "No tracking files found.")
    if small:
        sys.exit("Some tracking files are only LFS pointers: check that Git LFS is installed and run this again.")

    if a.pose:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            sys.exit("pip install huggingface_hub, then rerun with --pose.")
        out = DEST / "data" / "bodypose"
        for m in POSE_MATCHES:
            target = out / "raw" / f"{m}.jsonl.zip"
            if target.exists():
                print("already there:", target.relative_to(ROOT))
                continue
            print("downloading pose", m, "...")
            hf_hub_download(POSE_REPO, f"raw/{m}.jsonl.zip", repo_type="dataset", local_dir=out)
    print("Data ready in", DEST.relative_to(ROOT))


if __name__ == "__main__":
    main()
