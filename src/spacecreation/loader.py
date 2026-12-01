"""Load everything the notebook already computed and cached, so the dashboard starts in seconds.

    from spacecreation import loader
    core = loader.init("path/to/analytics-cup-football")

Needs one full run of notebooks/space_creation.ipynb first (it writes data/cache/expected_positions.pkl and
data/outputs/runs_enriched.pkl, results_<id>.pkl, passes.csv).
"""
from __future__ import annotations

import pickle
from collections import OrderedDict
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import core


class _NotebookUnpickler(pickle.Unpickler):
    """Objects pickled from the notebook point at __main__; resolve them in core instead."""

    def find_class(self, module, name):
        if module == "__main__":
            return getattr(core, name)
        return super().find_class(module, name)


def _attacking_half(runs: pd.DataFrame) -> pd.DataFrame:
    """Same labels as the notebook's taxonomy cell, for when only runs_full.pkl exists."""
    if "attacking_half" in runs:
        return runs
    dm = np.stack(runs.defence_map.values)
    tot = dm.sum(1)
    runs["opp_half_share"] = np.where(tot > 0, dm[:, core.COARSE.points[:, 0] > core.HALF_X].sum(1)
                                      / np.maximum(tot, 1e-12), np.nan)
    runs["created_opp_half"] = runs.created.clip(lower=0) * runs.opp_half_share.fillna(0)
    runs["attacking_half"] = np.where(runs.opp_half_share.notna(), runs.opp_half_share >= 0.5, runs.x_end > core.HALF_X)
    if "run_type" not in runs:
        runs["run_type"] = np.where(runs.kind == "carry", "carry (on ball)", runs.sk_event_subtype.fillna("unlabelled"))
    return runs


# Space zones, from the attacking team's point of view (it attacks toward +x, so its left is +y). Lane edges are the
# edges of the penalty box (20.16 m from the middle) and of the six-yard box widened to the penalty arc (9.16 m).
LANES = [("right_wing", "right wing"), ("right_half_space", "right half-space"), ("center", "center"),
         ("left_half_space", "left half-space"), ("left_wing", "left wing")]
DEPTHS = [("middle_third", "middle third of defense's half"), ("final_third", "final third"), ("penalty_box", "penalty box")]
LANE_EDGES = [-20.16, -9.16, 9.16, 20.16]


def zone_index(points: np.ndarray, length: float = 105.0):
    """Lane (0-4, see LANES) and depth (0-2, see DEPTHS; -1 = own half) of points in the attacking frame."""
    x, y = points[:, 0], points[:, 1]
    lane = np.digitize(y, LANE_EDGES)
    half = length / 2
    depth = np.where(x <= core.HALF_X, -1,
                     np.where((x >= half - 16.5) & (np.abs(y) <= 20.16), 2, np.where(x >= half - length / 3, 1, 0)))
    return lane, depth


def space_center(maps: np.ndarray):
    """Center (x, y) of the opened space in the opponent's half, for each row of coarse value-weighted maps."""
    pts = core.COARSE.points
    m = np.clip(maps, 0, None) * (pts[:, 0] > core.HALF_X)[None]
    tot = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = np.where(tot > 0, (m * pts[:, 0]).sum(1) / tot, np.nan)
        cy = np.where(tot > 0, (m * pts[:, 1]).sum(1) / tot, np.nan)
    return cx, cy


def zone_of(x, y, length: float = 105.0):
    """Lane and depth labels for points in the attacking frame ("" where there is no point or it is in the own half)."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    ok = np.isfinite(x) & np.isfinite(y)
    lane, depth = zone_index(np.stack([np.nan_to_num(x), np.nan_to_num(y)], 1), length)
    lanes = np.where(ok, np.array([l for _, l in LANES])[lane], "")
    depths = np.where(ok & (depth >= 0), np.array([d for _, d in DEPTHS])[np.clip(depth, 0, 2)], "")
    return lanes, depths


def space_zones(runs: pd.DataFrame) -> pd.DataFrame:
    """Where each movement's space opens: the lane and depth of the center of its opened space in the opponent's
    half (space_x, space_y, space_lane, space_depth, space_where). The movement's whole space in the opponent's half
    is credited to that zone (columns sp_<zone>), so lanes and depths each add up to created_opp_half."""
    if "defence_map" not in runs or "sp_center" in runs:
        return runs
    ok = runs.defence_map.notna().to_numpy()
    dm = np.zeros((len(runs), len(core.COARSE.points)))
    if ok.any():
        dm[ok] = np.stack(runs.defence_map[ok].values)
    cx, cy = space_center(dm)
    total = runs.created_opp_half.fillna(0).to_numpy()
    has = (total > 0) & np.isfinite(cx)
    lanes, depths = zone_of(np.where(has, cx, np.nan), np.where(has, cy, np.nan))
    runs["space_x"], runs["space_y"] = np.where(has, cx, np.nan), np.where(has, cy, np.nan)
    runs["space_lane"], runs["space_depth"] = lanes, depths
    for key, lab in LANES:
        runs["sp_" + key] = np.where(lanes == lab, total, 0.0)
    for key, lab in DEPTHS:
        runs["sp_" + key] = np.where(depths == lab, total, 0.0)
    runs["space_where"] = np.where(has, runs.space_lane + ", " + runs.space_depth, "")
    return runs


CORNER_FALLBACK_S = 6.0   # a corner with no set-play phase around it: its delivery is the first few seconds


def corner_windows(mid: int):
    """(frame_start, frame_end) of each corner-kick delivery in a match: from the corner (SkillCorner's
    game_interruption_before) to the end of the set-play phase it starts, or CORNER_FALLBACK_S if there isn't one.
    What follows the delivery (second balls, clearances, counters) is a new phase and is kept."""
    try:
        ev, ph = core.load_events(mid), core.load_phases(mid)
    except (FileNotFoundError, OSError):
        return []
    col = "game_interruption_before"
    if col not in ev:
        return []
    starts = sorted(ev.loc[ev[col].astype(str).str.startswith("corner"), "frame_start"].dropna().astype(int).unique())
    out = []
    for f0 in starts:
        sp = ph[(ph.team_in_possession_phase_type == "set_play") & (ph.frame_start <= f0 + 10 * 10)
                & (ph.frame_end >= f0)]
        f1 = int(sp.frame_end.max()) if len(sp) else int(f0 + CORNER_FALLBACK_S * 10)
        out.append((int(f0) - 20, f1))         # from just before the kick
    return out


def corner_flags(runs: pd.DataFrame) -> pd.DataFrame:
    """Flag movements that overlap a corner-kick delivery (column `corner`). Lists, filters and reports leave them
    out; the follow-up play after the delivery still counts."""
    if "corner" in runs:
        return runs
    runs["corner"] = False
    for mid, idx in runs.groupby("match_id").groups.items():
        w = corner_windows(int(mid))
        if not w:
            continue
        fs, fe = runs.loc[idx, "frame_start"].to_numpy(), runs.loc[idx, "frame_end"].to_numpy()
        hit = np.zeros(len(idx), bool)
        for a, b in w:
            hit |= (fs <= b) & (fe >= a)
        runs.loc[idx, "corner"] = hit
    return runs


def check_version(out: Path):
    """Warn when core.py is older than the saved results: the definitions notebook was rerun with new settings but
    scripts/extract_core.py wasn't, so anything reading core (dashboard, analysis notebooks) has stale settings."""
    import re
    import warnings
    files = sorted(out.glob("results_*_*.pkl"), key=lambda f: f.stat().st_mtime)
    if not files:
        return
    m = re.match(r"results_\d+_(.+)\.pkl$", files[-1].name)
    newest = m.group(1) if m else None
    if newest and newest != core.PIPELINE_VERSION:
        msg = (f"core.py says PIPELINE_VERSION = {core.PIPELINE_VERSION!r}, but the newest saved results are "
               f"{newest!r}. Run `python scripts/extract_core.py` so core.py matches the definitions notebook, then "
               f"restart this kernel (or the dashboard).")
        print("WARNING: " + msg)
        warnings.warn(msg, stacklevel=3)


def init(root, match_ids=None, verbose=True):
    root = Path(root).resolve()
    quick = os.environ.get("SPACECREATION_QUICK", "") == "1"   # quick mode: pose matches, separate folders
    work = root / "data" / "quick" if quick else root / "data"
    core.ROOT = root
    core.QUICK = quick
    core.DATA_DIR = root / "data" / "opendata" / "data"
    core.CACHE_DIR = work / "cache"
    core.OUT_DIR = work / "outputs"
    core.FIG_DIR = root / "figures" / "quick" if quick else root / "figures"
    if quick and not match_ids:
        match_ids = core.QUICK_MATCHES
    if not (core.DATA_DIR / "matches").is_dir():
        raise FileNotFoundError(f"No SkillCorner data at {core.DATA_DIR}")

    mids = list(match_ids) if match_ids else core.list_matches()
    core.match_ids = mids
    core.events_all = pd.concat([core.load_events(m) for m in mids], ignore_index=True)
    core.metas = {m: core.load_meta(m, core.events_all[core.events_all.match_id == m]) for m in mids}
    core.phases_all = {m: core.load_phases(m) for m in mids}
    core.players_all = pd.concat([core.metas[m].players.assign(match_id=m) for m in mids], ignore_index=True)
    core.team_names = {k: v for m in core.metas.values() for k, v in m.team_names.items()}
    mins = core.players_all.groupby("player_id").agg(name=("name", "first"), team_id=("team_id", "first"),
                                                     role=("role", lambda s: s.mode().iat[0]),
                                                     minutes_tip=("minutes_tip", "sum"), matches=("match_id", "nunique"))
    mins["team"] = mins.team_id.map(core.team_names)
    core.mins = mins
    core.value_surface = core.fit_value_surface(core.events_all)

    ep_path = core.CACHE_DIR / "expected_positions.pkl"
    if not ep_path.exists():
        raise FileNotFoundError(f"{ep_path} not found — run the notebook once first")
    with open(ep_path, "rb") as fh:
        cached = _NotebookUnpickler(fh).load()
    core.ep = cached["ep"] if isinstance(cached, dict) else cached

    out = core.OUT_DIR
    check_version(out)
    runs_path = out / "runs_enriched.pkl" if (out / "runs_enriched.pkl").exists() else out / "runs_full.pkl"
    with open(runs_path, "rb") as fh:
        core.RUNS = corner_flags(space_zones(_attacking_half(_NotebookUnpickler(fh).load())))
    core.PASSES = pd.read_csv(out / "passes.csv") if (out / "passes.csv").exists() else pd.DataFrame()
    if verbose:
        print(f"Loaded {len(mids)} matches, {len(core.RUNS):,} movements ({runs_path.name}), "
              f"{len(core.PASSES):,} passes")
    return core


class ContextCache:
    """Keep the last few matches' tracking in memory (each is ~50–100 MB)."""

    def __init__(self, size=3):
        self.size, self._d = size, OrderedDict()

    def get(self, mid):
        mid = int(mid)
        if mid in self._d:
            self._d.move_to_end(mid)
            return self._d[mid]
        ctx = core.build_ctx(mid)
        self._d[mid] = ctx
        if len(self._d) > self.size:
            self._d.popitem(last=False)
        return ctx
