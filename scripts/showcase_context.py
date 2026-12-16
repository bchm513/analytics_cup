"""Put each showcase play (app/showcase.csv) next to the league pattern, the player's habits and the teams' zone
tendencies, from the saved results of the full run. Nothing is rescored; takes about a minute.

    python scripts/showcase_context.py

Writes data/outputs/zones/showcase_context.md (one section per play) and showcase_context.csv. Notebook 04 runs the
same thing in section 9. See src/spacecreation/tendencies.py for what each number means.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spacecreation import loader, tendencies  # noqa: E402

core = loader.init(ROOT)
T, md = tendencies.showcase_context(core, ROOT / "app" / "showcase.csv")
print(md)
print(f"\nSaved {len(T)} plays to {core.OUT_DIR / 'zones' / 'showcase_context.md'}")
