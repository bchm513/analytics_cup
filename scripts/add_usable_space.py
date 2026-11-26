"""One-off patch: make the beneficiary code also return its per-spot "usable space" surface, so the dashboard can
draw it as contours (strong lines where a teammate can use the space, faint where nobody can).

It edits find_beneficiary in notebooks/space_creation.ipynb (two extra return values, nothing else changes: same
scores, same green star, no rescore needed) and then regenerates src/spacecreation/core.py with extract_core.py.
Safe to run twice.

    python scripts\\add_usable_space.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "space_creation.ipynb"
OLD = "ranking=ranking, frame_idx=int(i))"
NEW = ("ranking=ranking, frame_idx=int(i),\n"
       "                usable=score.max(0), owner=trk.player_ids[att][np.argmax(score, axis=0)])")

nb = json.loads(NB.read_text(encoding="utf-8"))
cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "def find_beneficiary" in "".join(c["source"])]
if len(cells) != 1:
    sys.exit(f"Expected one cell defining find_beneficiary, found {len(cells)}; nothing changed.")
src = "".join(cells[0]["source"])
if "usable=score.max(0)" in src:
    print("Notebook already patched.")
elif src.count(OLD) != 1:
    sys.exit("Couldn't find the end of find_beneficiary's return statement; nothing changed.")
else:
    cells[0]["source"] = src.replace(OLD, NEW).splitlines(True)
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Patched find_beneficiary in", NB.name)
subprocess.run([sys.executable, str(ROOT / "scripts" / "extract_core.py")], check=True, cwd=ROOT)
print("Done: restart the dashboard.")
