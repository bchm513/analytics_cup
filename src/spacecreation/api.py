"""A small, stable entry point to the space-creation model.

    from spacecreation import api
    api.load(".")                                    # project folder with data/ (after running the pipeline once)
    api.movements(match_id=1925299).head()           # every scored movement, with the space it created
    api.score_movement(1925299, player_id=..., frame_start=..., frame_end=...)   # score any window yourself
    api.top_space_creators(10)

`load` reads what `notebooks/space_creation.ipynb` saved (results, expected-position model, value surface).
`score_movement` runs the full model on any off-ball window: where each defender would have been, which ones the
movement pulls away (and whether a teammate covers the spot), and the value-weighted space that opens.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import core, loader

_CTX = loader.ContextCache(size=3)
PUBLIC_COLUMNS = ["match_id", "player_id", "team_id", "kind", "frame_start", "frame_end", "period", "phase",
                  "run_type", "speed_avg", "distance", "n_dragged", "n_dragged_covered", "dragged_ids", "created",
                  "created_opp_half", "sk_event_id", "sk_event_subtype"]


def load(root: str | Path = ".", quick: bool = False, verbose: bool = True):
    """Load the saved results from a project folder. quick=True reads the quick-mode results (two pose matches)."""
    import os
    if quick:
        os.environ["SPACECREATION_QUICK"] = "1"
    return loader.init(Path(root), verbose=verbose)


def _need_loaded():
    if not hasattr(core, "RUNS"):
        raise RuntimeError("Call spacecreation.api.load(<project folder>) first.")


def movements(match_id: int | None = None, player_id: int | None = None) -> pd.DataFrame:
    """Scored movements (runs and carries) with the space each created, optionally for one match or player."""
    _need_loaded()
    R = core.RUNS
    if match_id is not None:
        R = R[R.match_id == int(match_id)]
    if player_id is not None:
        R = R[R.player_id == int(player_id)]
    out = R[[c for c in PUBLIC_COLUMNS if c in R]].copy()
    out.insert(2, "player", out.player_id.map(core.mins["name"]))
    return out


def top_space_creators(n: int = 20, min_movements: int = 10) -> pd.DataFrame:
    """Players ranked by total space created in the opponent's half."""
    _need_loaded()
    R = core.RUNS
    g = R.groupby("player_id").agg(movements=("created_opp_half", "size"),
                                   creates_space=("created_opp_half", lambda s: (s > 0).mean()),
                                   space=("created_opp_half", "sum"))
    g = g[g.movements >= min_movements].sort_values("space", ascending=False).head(n)
    g.insert(0, "player", g.index.map(core.mins["name"]))
    g.insert(1, "team", g.index.map(core.mins["team"]))
    return g


def score_movement(match_id: int, player_id: int, frame_start: int, frame_end: int, kind: str = "off_ball") -> dict:
    """Run the space model on any window of one player's play (frames as in SkillCorner's tracking). kind is
    "off_ball" for a run or "carry" for a carry (use the movement's own kind to reproduce a saved result).

    Returns: created (value-weighted space opened for teammates), created_opp_half (the part in the opponent's half),
    n_dragged (defenders pulled away and left open), n_dragged_covered (pulled, but a teammate covered the spot),
    dragged_ids, abnormal (whether the movement stands out from the team's own shift) and rel_move_m."""
    _need_loaded()
    ctx = _CTX.get(int(match_id))
    trk = ctx.trk
    cols = np.flatnonzero(trk.player_ids == int(player_id))
    if not len(cols):
        raise ValueError(f"Player {player_id} isn't in the tracking for match {match_id}.")
    j = int(cols[0])
    a, b = np.searchsorted(trk.frames, [int(frame_start), int(frame_end) + 1])
    if b - a < 2:
        raise ValueError("The window must cover at least two tracked frames.")
    speed = np.linalg.norm(trk.vel, axis=-1)
    role = dict(zip(ctx.meta.players.player_id, ctx.meta.players.role))
    rec = core._movement_record(trk, role, j, int(a), int(b), kind, speed)
    row = next(pd.DataFrame([rec], index=[f"{match_id}:{player_id}:{frame_start}"]).itertuples())
    res = core.score_run(ctx, row)
    out = {k: res.get(k) for k in ("created", "n_dragged", "n_dragged_covered", "abnormal", "rel_move_m")}
    out["dragged_ids"] = [int(p) for p in res.get("dragged_ids", [])]
    if res.get("defence_map") is not None:
        tmp = pd.DataFrame([dict(res, x_end=rec["x_end"], kind=kind, sk_event_subtype=None)])
        out["created_opp_half"] = float(loader._attacking_half(tmp).created_opp_half.iloc[0])
    return out
