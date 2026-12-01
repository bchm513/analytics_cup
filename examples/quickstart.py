"""Quick start: load the saved results and score a movement yourself.

Run from the project folder after the pipeline has run once (python scripts/run_all.py --quick is enough):
    python examples/quickstart.py            # full results
    python examples/quickstart.py --quick    # quick-mode results
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spacecreation import api  # noqa: E402

api.load(Path(__file__).resolve().parents[1], quick="--quick" in sys.argv)

print("\nTop space creators:")
print(api.top_space_creators(5).round(3).to_string())

R = api.movements()
best = R.sort_values("created_opp_half", ascending=False).iloc[0]
print(f"\nBiggest single movement: {best.player} ({best.kind}), match {best.match_id}, "
      f"frames {best.frame_start}-{best.frame_end}")

# score the same player's window yourself, then a slightly longer one
for extra in (0, 10):
    res = api.score_movement(best.match_id, best.player_id, best.frame_start, best.frame_end + extra, kind=best.kind)
    print(f"  window +{extra} frames: space {res['created_opp_half']:.3f}, defenders pulled and left open "
          f"{res['n_dragged']}, pulled but covered {res['n_dragged_covered']}")
