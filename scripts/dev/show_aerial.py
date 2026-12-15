"""List the set-piece restarts where the ball flew over players who got tagged with a possession, and how much longer
each set-piece window now runs because those fly-overs are skipped (loader.real_possessions). Reads the events and
cached tracking only: takes seconds, nothing is rescored.

    python scripts/dev/show_aerial.py                  # every match, the 15 restarts whose window grew most
    python scripts/dev/show_aerial.py --top 40
    python scripts/dev/show_aerial.py --match 1996435  # one match, every restart with a fly-over
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spacecreation import loader, review  # noqa: E402


def restart_kind(pp, k):
    """'corner', 'free kick', 'goal kick' from SkillCorner's tag on the restart (or on the possession before it)."""
    for tag in (pp.game_interruption_before.iat[k] if "game_interruption_before" in pp else None,
                pp.game_interruption_after.iat[k - 1] if "game_interruption_after" in pp and k > 0 else None):
        t = str(tag or "")
        if t.startswith(loader.SET_PIECES):
            return t.replace("_for", "").replace("_against", "").replace("_", " ")
    return "set piece"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, help="one match id")
    ap.add_argument("--top", type=int, default=15, help="how many restarts to list (all matches)")
    a = ap.parse_args()
    core = loader.init(ROOT, verbose=False)
    clock = review.event_clock(core)
    names = core.mins["name"] if "name" in core.mins else pd.Series(dtype=str)
    mids = [a.match] if a.match else sorted(int(m) for m in core.RUNS.match_id.unique())
    rows, n_pp, n_air = [], 0, 0
    for mid in mids:
        ev = core.load_events(mid)
        pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
        real = loader.real_possessions(mid, pp)
        n_pp, n_air = n_pp + len(pp), n_air + int((~real).sum())
        if real.all():
            continue
        z = np.load(core.CACHE_DIR / f"{mid}_tracking.npz", allow_pickle=True)
        frames, bz = z["frames"], z["ball"][:, 2]
        loader.SET_PIECE_REAL_ONLY = False
        old = loader.set_piece_windows(mid)
        loader.SET_PIECE_REAL_ONLY = True
        new = loader.set_piece_windows(mid)
        name = core.metas[mid].team_names if mid in core.metas else {}
        for (a0, b0), (_, b1) in zip(old, new):
            hit = pp[(pp.frame_start >= a0) & (pp.frame_start <= b1) & ~real]
            if not len(hit):
                continue
            kz = [bz[np.searchsorted(frames, f0):max(np.searchsorted(frames, f1, side="right"),
                                                     np.searchsorted(frames, f0) + 1)] for f0, f1 in
                  zip(hit.frame_start, hit.frame_end)]
            k = int(np.flatnonzero(pp.frame_start.to_numpy() >= a0)[0])     # the restart
            restart = pp.iloc[k]
            rows.append(dict(
                match=mid, clock=clock(mid, int(restart.frame_start)),
                team=name.get(int(restart.team_id), str(restart.team_id)), restart=restart_kind(pp, k),
                flown_over=(", ".join(f"{names.get(int(p), str(p)) if pd.notna(p) else '?'} ({np.nanmin(h):.1f} m)"
                                      for p, h in list(zip(hit.player_id, kz))[:3])
                            + (f" +{len(hit) - 3} more" if len(hit) > 3 else "")),
                window_before_s=round((b0 - a0) / 10, 1), window_now_s=round((b1 - a0) / 10, 1)))
    print(f"{n_pp:,} possessions in {len(mids)} match(es); {n_air:,} were the ball flying over a player.")
    if not n_air:
        print("None found: this tracking has no ball height, so the fix changes nothing yet.")
        return
    D = pd.DataFrame(rows)
    if not len(D):
        print("None of them fell inside a set-piece window.")
        return
    D["longer_s"] = D.window_now_s - D.window_before_s
    D = D.sort_values("longer_s", ascending=False)
    print(f"{len(D)} set-piece restarts had a fly-over; {int((D.longer_s > 0).sum())} now run longer "
          f"(by {D.longer_s[D.longer_s > 0].median() if (D.longer_s > 0).any() else 0:.1f} s at the median).\n")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print((D if a.match else D.head(a.top)).to_string(index=False))
    print("\nTo watch one in the dashboard: pick the match, type its clock (e.g. 18:33) in the clock box and press "
          "Go. Ball height isn't drawn, so watch for the kick and where it comes down.")


if __name__ == "__main__":
    main()
