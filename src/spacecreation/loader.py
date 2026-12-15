"""Load everything the notebook already computed and cached, so the dashboard starts in seconds.

    from spacecreation import loader
    core = loader.init("path/to/analytics-cup-football")

Needs one full run of notebooks/01_pipeline.ipynb first (it writes data/cache/expected_positions.pkl and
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


SET_PIECES = ("corner", "free_kick", "goal_kick")   # restarts left out (add "throw_in" to leave those out too)
SET_PIECE_PASSES = 3      # ...until this many more possessions after the restart (the restart and two more; 2
                          #    until review set 4, which still found goal-kick plays)
SET_PIECE_MAX_S = 20.0    # ...but never longer than this after the restart
SET_PIECE_REAL_ONLY = True    # count only real possessions toward SET_PIECE_PASSES: while a kick is in the air,
                              #    SkillCorner tags possessions to players it flies over (Ben, review set 4)
KEEPER_KICKS_AS_SET_PIECE = True   # a long keeper kick from open play (a punt or kick after a catch) plays like a goal
                                   #    kick: same window, left out the same way (review set 9, R10; ~2.6% of the pool)
KEEPER_LONG_M = 35.0               # ...a keeper's pass this long, or tagged "long" by SkillCorner
AERIAL_MAX_Z_M = 1.8          # ...a possession is real if the ball comes down to this height (m) during it, or it is
                              #    a header; one the ball only passes over doesn't count
SET_PIECE_DEAD_MAX_S = 60.0   # the dead ball before the restart (players walking into position) is left out too,
                              #    from the end of the last possession, up to this long
SETTLED_POSS_S = 3.0      # "settled possession": the team's spell on the ball lasts at least this long


def real_possessions(mid: int, pp: pd.DataFrame) -> np.ndarray:
    """Which possessions are real touches: the ball comes down to AERIAL_MAX_Z_M or lower at some point during it
    (from the tracking's ball height), or SkillCorner marks it a header. When the ball's height isn't available
    (no cached tracking, or no height in the data), every possession counts as real."""
    ok = np.ones(len(pp), bool)
    path = core.CACHE_DIR / f"{mid}_tracking.npz"
    if not len(pp) or not path.exists():
        return ok
    try:
        z = np.load(path, allow_pickle=True)
        frames, bz = z["frames"], z["ball"][:, 2]
    except Exception:
        return ok
    if not np.nanmax(np.nan_to_num(bz, nan=0.0)) > 0:          # no ball height in this match's data
        return ok
    head = pp["is_header"].fillna(False).astype(bool).to_numpy() if "is_header" in pp else np.zeros(len(pp), bool)
    a = np.searchsorted(frames, pp.frame_start.to_numpy())
    b = np.searchsorted(frames, pp.frame_end.to_numpy(), side="right")
    for n, (i, j) in enumerate(zip(a, b)):
        h = bz[i:max(j, i + 1)]
        h = h[~np.isnan(h)]
        if len(h) and h.min() > AERIAL_MAX_Z_M and not head[n]:
            ok[n] = False
    return ok


def set_piece_windows(mid: int):
    """(frame_start, frame_end) of each set-piece restart in a match. A restart is the first possession after the
    ball went dead, tagged by SkillCorner as game_interruption_before on that possession, or as
    game_interruption_after on the one before it (some restarts carry only one of the two). The window runs from
    when the ball went dead (the end of the previous possession, at most SET_PIECE_DEAD_MAX_S before), so players
    walking into position for a goal kick don't count, until possession has moved on SET_PIECE_PASSES more times
    (counting only real possessions, not players the ball flew over: see real_possessions) or
    the end of a set-play phase that started with it, whichever is later; at most SET_PIECE_MAX_S after the
    restart. The play that follows still counts."""
    try:
        ev, ph = core.load_events(mid), core.load_phases(mid)
    except (FileNotFoundError, OSError):
        return []
    if "game_interruption_before" not in ev:
        return []
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    before = pp.game_interruption_before.astype(str).str.startswith(SET_PIECES).to_numpy()
    after = (pp.game_interruption_after.astype(str).str.startswith(SET_PIECES).shift(1, fill_value=False).to_numpy()
             if "game_interruption_after" in pp else np.zeros(len(pp), bool))
    real = real_possessions(mid, pp) if SET_PIECE_REAL_ONLY else np.ones(len(pp), bool)
    out = []
    for k in np.flatnonzero(before | after):
        f0 = int(pp.frame_start.iat[k])
        dead = int(pp.frame_end.iat[k - 1]) if k > 0 else f0 - 20      # when the ball went dead
        a0 = max(min(dead, f0 - 20), f0 - int(SET_PIECE_DEAD_MAX_S * 10))
        later = np.flatnonzero(real[k + 1:]) + k + 1                    # real possessions after the restart
        nxt = int(later[SET_PIECE_PASSES - 1]) if len(later) >= SET_PIECE_PASSES else len(pp)
        f1 = int(pp.frame_start.iat[nxt]) if nxt < len(pp) else f0 + int(SET_PIECE_MAX_S * 10)
        sp = ph[(ph.team_in_possession_phase_type == "set_play") & (ph.frame_start <= f0 + 100) & (ph.frame_end >= f0)]
        if len(sp):
            f1 = max(f1, int(sp.frame_end.max()))
        out.append((a0, min(f1, f0 + int(SET_PIECE_MAX_S * 10))))
    if KEEPER_KICKS_AS_SET_PIECE:
        out += [(f0, f1) for f0, f1, *_ in keeper_kick_windows(mid, pp, real)]
    return out


def keeper_kick_windows(mid: int, pp: pd.DataFrame | None = None, real: np.ndarray | None = None):
    """(frame_start, frame_end, team_id, pass_m) for each long keeper kick from open play: a keeper's possession that
    ends in a pass of at least KEEPER_LONG_M (or tagged long) and isn't a set-piece restart. The window runs from his
    possession until SET_PIECE_PASSES real touches later, at most SET_PIECE_MAX_S, as for set pieces."""
    if pp is None:
        ev = core.load_events(mid)
        pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    if not len(pp) or "player_position" not in pp:
        return []
    real = real if real is not None else real_possessions(mid, pp)
    gk = pp.player_position.astype(str).eq("GK")
    dist = pp.pass_distance if "pass_distance" in pp else pd.Series(np.nan, pp.index)
    rng = pp.pass_range.astype(str) if "pass_range" in pp else pd.Series("", pp.index)
    long_pass = pp.end_type.astype(str).eq("pass") & (rng.eq("long") | (dist.fillna(0) >= KEEPER_LONG_M))
    restart = (pp.game_interruption_before.astype(str).str.startswith(SET_PIECES)
               if "game_interruption_before" in pp else pd.Series(False, pp.index))
    out = []
    for k in np.flatnonzero((gk & long_pass & ~restart).to_numpy()):
        f0 = int(pp.frame_start.iat[k])
        later = np.flatnonzero(real[k + 1:]) + k + 1
        nxt = int(later[SET_PIECE_PASSES - 1]) if len(later) >= SET_PIECE_PASSES else len(pp)
        f1 = int(pp.frame_start.iat[nxt]) if nxt < len(pp) else f0 + int(SET_PIECE_MAX_S * 10)
        out.append((f0, min(f1, f0 + int(SET_PIECE_MAX_S * 10)), int(pp.team_id.iat[k]),
                    float(dist.iat[k]) if pd.notna(dist.iat[k]) else np.nan))
    return out


def possession_spells(mid: int):
    """(team_id, frame_start, frame_end) of each spell on the ball: consecutive SkillCorner possessions by one team."""
    try:
        ev = core.load_events(mid)
    except (FileNotFoundError, OSError):
        return []
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start")
    spells, cur = [], None
    for r in pp.itertuples():
        if cur and r.team_id == cur[0] and r.frame_start - cur[2] <= 30:
            cur[2] = max(cur[2], int(r.frame_end))
        else:
            if cur:
                spells.append(tuple(cur))
            cur = [r.team_id, int(r.frame_start), int(r.frame_end)]
    if cur:
        spells.append(tuple(cur))
    return spells


def play_flags(runs: pd.DataFrame) -> pd.DataFrame:
    """Two flags on every movement. `set_piece`: it overlaps a set-piece restart (left out of lists, team plays,
    reviews and reports). `poss_spell_s`: how long the team's spell on the ball around it lasted (the dashboard's
    "Settled possession" filter keeps spells of at least SETTLED_POSS_S)."""
    if "set_piece" in runs:
        return runs
    runs["set_piece"] = False
    runs["poss_spell_s"] = np.nan
    for mid, idx in runs.groupby("match_id").groups.items():
        fs, fe = runs.loc[idx, "frame_start"].to_numpy(), runs.loc[idx, "frame_end"].to_numpy()
        hit = np.zeros(len(idx), bool)
        for a, b in set_piece_windows(int(mid)):
            hit |= (fs <= b) & (fe >= a)
        runs.loc[idx, "set_piece"] = hit
        spells = possession_spells(int(mid))
        if spells:
            st = np.array([s[1] for s in spells]); en = np.array([s[2] for s in spells])
            tm = np.array([s[0] for s in spells])
            teams = runs.loc[idx, "team_id"].to_numpy()
            dur = np.full(len(idx), np.nan)
            for n, (f, t) in enumerate(zip(fs, teams)):
                k = np.flatnonzero((st <= f + 10) & (en >= f) & (tm == t))
                if len(k):
                    dur[n] = (en[k[0]] - st[k[0]]) / 10
            runs.loc[idx, "poss_spell_s"] = dur
    runs["corner"] = runs["set_piece"]          # older name, kept so older notebooks still run
    return runs


PASS_MODEL_FILE = "pass_model.pkl"


class SmoothCalibrator:
    """Maps a model's raw chance onto real outcomes with a smooth, increasing curve (logistic on the log-odds, as in
    Platt scaling). An isotonic fit is a staircase: every raw chance on one step gets the same number, so different
    runners showed identical percentages. Fitted by scripts/fit_pass_model.py."""

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression
        x = self._logit(p)
        self.lr = LogisticRegression(C=1e6).fit(x[:, None], np.asarray(y, int))
        return self

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def predict(self, p):
        return self.lr.predict_proba(self._logit(p)[:, None])[:, 1]


class CalibratedPassModel:
    """The fitted trees followed by their calibration to real pass outcomes (both from scripts/fit_pass_model.py)."""

    def __init__(self, model, calibrator=None):
        self.model, self.calibrator = model, calibrator

    def predict(self, X):
        p = self.model.predict(X)
        return self.calibrator.predict(p) if self.calibrator is not None else p


class CalibratedChoiceModel:
    """The played model (how often a player picks a pass like this) followed by its calibration."""

    def __init__(self, model, calibrator=None):
        self.model, self.calibrator = model, calibrator

    def predict(self, X):
        p = self.model.predict_proba(X)[:, 1]
        return self.calibrator.predict(p) if self.calibrator is not None else p


MODELS_DIR = "models"     # fitted on all 20 matches and kept in the repository, so a quick run uses them too
QUICK_BUNDLE_DIR = "quick_results"   # the full run's results for the two quick matches (scripts/export_quick_bundle.py)


def load_pass_model(root: Path, out: Path):
    """The pass-success model from scripts/fit_pass_model.py: data/outputs/pass_model.pkl from a full run, else the
    copy kept in models/ (what a fresh clone's quick run uses). None means core.pass_success uses its stand-in;
    core.PASS_MODEL_SOURCE says which ("full run", "models/", "stand-in")."""
    import pickle
    core.PASS_MODEL_SOURCE = "stand-in"
    for f, src in ((Path(root) / "data" / "outputs" / PASS_MODEL_FILE, "full run"),
                   (Path(out) / PASS_MODEL_FILE, "full run"),
                   (Path(root) / MODELS_DIR / PASS_MODEL_FILE, "models/")):
        if f.exists():
            try:
                with open(f, "rb") as fh:
                    m = pickle.load(fh)
                core.CHOICE_MODEL = (CalibratedChoiceModel(m["choice_model"], m.get("choice_calibrator"))
                                     if m.get("choice_model") is not None else None)
                core.CHOICE_AUC = float(m.get("choice_auc", float("nan")))
                core.PASS_MODEL_FEATURES = list(m.get("features") or core.PASS_FEATURES)   # what each was fitted on
                core.CHOICE_FEATURES = list(m.get("choice_features") or core.PASS_MODEL_FEATURES)
                core.PASS_MODEL_SOURCE = src
                return CalibratedPassModel(m["model"], m.get("calibrator"))
            except Exception as e:                          # an unreadable file: say so and carry on without it
                print(f"Couldn't load {f} ({e}); using the stand-in pass model.")
                core.PASS_MODEL_SOURCE = "unreadable"           # usually saved with other numpy/scikit-learn versions
    return None


def check_version(out: Path):
    """Warn when core.py is older than the saved results: 01_pipeline.ipynb was rerun with new settings but
    scripts/extract_core.py wasn't, so anything reading core (dashboard, the other notebooks) has stale settings."""
    import re
    import warnings
    files = sorted(out.glob("results_*_*.pkl"), key=lambda f: f.stat().st_mtime)
    if not files:
        return
    m = re.match(r"results_\d+_(.+)\.pkl$", files[-1].name)
    newest = m.group(1) if m else None
    if newest and newest != core.PIPELINE_VERSION:
        msg = (f"core.py says PIPELINE_VERSION = {core.PIPELINE_VERSION!r}, but the newest saved results are "
               f"{newest!r}. Run `python scripts/extract_core.py` so core.py matches 01_pipeline.ipynb, then "
               f"restart this kernel (or the dashboard).")
        print("WARNING: " + msg)
        warnings.warn(msg, stacklevel=3)


def load_room_threshold(out: Path, root: Path | None = None):
    """ROOM_MIN_M2 from scripts/fit_room_threshold.py (data/outputs/room_threshold.json, else the copy in models/);
    the default in core.py stays when neither exists."""
    import json
    f = Path(out) / "room_threshold.json"
    if not f.exists() and root is not None:
        f = Path(root) / "data" / "outputs" / "room_threshold.json"
    if not f.exists() and root is not None:
        f = Path(root) / MODELS_DIR / "room_threshold.json"
    if f.exists():
        try:
            d = json.loads(f.read_text())
            core.ROOM_MIN_M2 = float(d["room_min_m2"])
            if d.get("keep_x") and d.get("keep_y"):            # the keep chance by room (core.keep_chance)
                core.ROOM_KEEP_X, core.ROOM_KEEP_Y = list(d["keep_x"]), list(d["keep_y"])
        except Exception as exc:                       # a bad file never stops the dashboard
            print(f"WARNING: couldn't read {f}: {exc!r}")


USABLE_FILE = "usable_space.csv"


GROSS_FILE = "space_gross.csv"   # scripts/add_gross_space.py


def merge_gross(runs, out):
    """Gross space (what the pull opened) and lost space (what the pulled defenders now cover) per movement, from
    scripts/add_gross_space.py, unless the results already have them (a rescore with the current code). Movements that
    pulled nobody have 0 for both; credited ones not in the file stay empty."""
    if "created_gross" in runs and runs.created_gross.notna().any():
        return runs
    runs = runs.copy()
    none = runs.n_dragged.fillna(0) <= 0
    runs["created_gross"] = np.where(none, 0.0, np.nan)
    runs["created_lost"] = np.where(none, 0.0, np.nan)
    f = Path(out) / GROSS_FILE
    if f.exists():
        G = pd.read_csv(f).set_index("run_index")
        hit = runs.index.intersection(G.index)
        runs.loc[hit, "created_gross"] = G.loc[hit, "created_gross"].values
        runs.loc[hit, "created_lost"] = G.loc[hit, "created_lost"].values
    return runs


def merge_usable(runs: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Add `usable_space` (and the pass chance, keep chance and room behind it) from scripts/score_usable.py:
    the space a movement opened, at its peak, weighted by how good the best pass into each pocket of it is. Only
    credited movements have it; the file is skipped when it was made for another PIPELINE_VERSION."""
    f = Path(out) / USABLE_FILE
    if not f.exists() or "usable_space" in runs:
        return runs
    U = pd.read_csv(f)
    if "pipeline_version" in U and len(U) and str(U.pipeline_version.iat[0]) != str(core.PIPELINE_VERSION):
        return runs
    U = U.set_index("run_index")[["usable_share", "usable_space", "pass_p", "keep", "room_m2"]]
    return runs.join(U, how="left")


STARTUP_CACHE = True      # keep everything init loads in one file, so later starts read it back in seconds
_STARTUP_ATTRS = ("match_ids", "events_all", "metas", "phases_all", "players_all", "team_names", "mins",
                  "value_surface", "ep", "RUNS", "PASSES")
_FLAG_SETTINGS = ("SET_PIECES", "SET_PIECE_PASSES", "SET_PIECE_MAX_S", "SET_PIECE_DEAD_MAX_S", "SET_PIECE_REAL_ONLY",
                  "AERIAL_MAX_Z_M", "KEEPER_KICKS_AS_SET_PIECE", "KEEPER_LONG_M", "SETTLED_POSS_S", "USABLE_FILE")


def _startup_key(mids, out):
    """Everything the loaded state depends on: the version, the matches, every input file's time stamp, this file's
    and core.py's (code changes) and the set-piece settings. Any change means a fresh load."""
    import hashlib
    files = [out / "runs_enriched.pkl", out / "runs_full.pkl", out / "runs.pkl", out / "passes.csv", out / USABLE_FILE,
             out / GROSS_FILE, out / "expected_positions.pkl", out / "value_surface.pkl",
             core.CACHE_DIR / "expected_positions.pkl", Path(__file__), Path(core.__file__)]
    for m in mids:
        d = core.DATA_DIR / "matches" / str(m)
        files += sorted(d.iterdir()) if d.is_dir() else []
        files.append(core.CACHE_DIR / f"{m}_tracking.npz")
    stamps = [(str(f), f.stat().st_mtime_ns) for f in files if f.exists()]
    settings = [(k, repr(globals()[k])) for k in _FLAG_SETTINGS]
    raw = repr((core.PIPELINE_VERSION, [int(m) for m in mids], stamps, settings))
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _startup_load(path):
    import pickle
    try:
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        for k in _STARTUP_ATTRS:
            setattr(core, k, state[k])
        return True
    except Exception as e:                                  # an old or broken file: load from scratch
        print(f"Start-up cache skipped ({e!r}).")
        return False


def _startup_save(path):
    import pickle
    try:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump({k: getattr(core, k) for k in _STARTUP_ATTRS}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
        olds = sorted(path.parent.glob("startup_*.pkl"), key=lambda f: f.stat().st_mtime, reverse=True)
        for f in olds[2:]:                                  # keep the two newest (some scripts use other settings)
            f.unlink(missing_ok=True)
    except Exception as e:                                  # caching is a nice-to-have
        print(f"Start-up cache not saved ({e!r}).")


def _memo_events():
    """Read each match's events once per session (they were parsed three times on every start)."""
    f = core.load_events
    if getattr(f, "_memo", False):
        return
    seen = {}

    def load_events(mid):
        mid = int(mid)
        if mid not in seen:
            seen[mid] = f(mid)
        return seen[mid]
    load_events._memo = True
    core.load_events = load_events


MIN_LIVE_S = 0.3   # sets 13 and 16: a movement whose team passes within this long of its start (start, peak and pass on
                   # the same frame or two) can't be judged; left out of the movement list and the review draws


def add_live_window(runs: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    """`live_s` on every movement: seconds from its start to his team's next pass, when the drawing stops (NaN when
    the data has no later pass)."""
    runs["live_s"] = np.nan
    if not len(passes):
        return runs
    P = passes[["match_id", "team_id", "frame_pass"]].sort_values("frame_pass")
    for (m, t), g in runs.groupby(["match_id", "team_id"]):
        f = P[(P.match_id == m) & (P.team_id == t)].frame_pass.to_numpy()
        if not len(f):
            continue
        k = np.searchsorted(f, g.frame_start.to_numpy())
        ok = k < len(f)
        runs.loc[g.index[ok], "live_s"] = (f[k[ok]] - g.frame_start.to_numpy()[ok]) / 10
    return runs


def long_enough(runs: pd.DataFrame) -> pd.Series:
    """Movements with at least MIN_LIVE_S between their start and the next pass (unknown counts as long enough)."""
    if "live_s" not in runs:
        return pd.Series(True, index=runs.index)
    return runs.live_s.isna() | (runs.live_s >= MIN_LIVE_S)


def init(root, match_ids=None, verbose=True):
    root = Path(root).resolve()
    quick = os.environ.get("SPACECREATION_QUICK", "") == "1"   # quick mode: pose matches, separate folders
    work = root / "data" / "quick" if quick else root / "data"
    # quick mode reads the full run's saved results (quick_results/) unless it is rescoring the two matches itself
    # (run_all.py --quick --rescore sets SPACECREATION_QUICK_LOCAL=1, and the notebooks always score)
    bundle = root / QUICK_BUNDLE_DIR
    core.QUICK_BUNDLE = bool(quick and (bundle / "runs.pkl").exists()
                             and os.environ.get("SPACECREATION_QUICK_LOCAL", "") != "1")
    core.ROOT = root
    core.QUICK = quick
    core.DATA_DIR = root / "data" / "opendata" / "data"
    core.CACHE_DIR = work / "cache"
    core.OUT_DIR = bundle if core.QUICK_BUNDLE else work / "outputs"
    core.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core.FIG_DIR = root / "figures" / "quick" if quick else root / "figures"
    core.PASS_MODEL = load_pass_model(root, core.OUT_DIR)
    load_room_threshold(core.OUT_DIR, root)
    if quick and not match_ids:
        match_ids = core.QUICK_MATCHES
    if not (core.DATA_DIR / "matches").is_dir():
        raise FileNotFoundError(f"No SkillCorner data at {core.DATA_DIR}")

    mids = list(match_ids) if match_ids else core.list_matches()
    _memo_events()
    out = core.OUT_DIR
    cache_file = core.CACHE_DIR / f"startup_{_startup_key(mids, out)}.pkl" if STARTUP_CACHE else None
    if cache_file is not None and cache_file.exists() and _startup_load(cache_file):
        check_version(out)
        if "live_s" not in core.RUNS:              # a cache saved before live_s existed
            core.RUNS = add_live_window(core.RUNS, core.PASSES)
        if verbose:
            print(f"Loaded {len(mids)} matches, {len(core.RUNS):,} movements, {len(core.PASSES):,} passes "
                  f"(start-up cache)")
        return core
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
    if core.QUICK_BUNDLE and (bundle / "value_surface.pkl").exists():   # the full run's, from all 20 matches
        with open(bundle / "value_surface.pkl", "rb") as fh:
            core.value_surface = _NotebookUnpickler(fh).load()

    ep_path = bundle / "expected_positions.pkl" if core.QUICK_BUNDLE else core.CACHE_DIR / "expected_positions.pkl"
    if not ep_path.exists():
        raise FileNotFoundError(f"{ep_path} not found — run the notebook once first")
    with open(ep_path, "rb") as fh:
        cached = _NotebookUnpickler(fh).load()
    core.ep = cached["ep"] if isinstance(cached, dict) else cached

    out = core.OUT_DIR
    check_version(out)
    runs_path = (out / "runs.pkl" if core.QUICK_BUNDLE else
                 out / "runs_enriched.pkl" if (out / "runs_enriched.pkl").exists() else out / "runs_full.pkl")
    with open(runs_path, "rb") as fh:
        core.RUNS = play_flags(space_zones(_attacking_half(_NotebookUnpickler(fh).load())))
    core.PASSES = pd.read_csv(out / "passes.csv") if (out / "passes.csv").exists() else pd.DataFrame()
    core.RUNS = merge_usable(core.RUNS, out)
    core.RUNS = merge_gross(core.RUNS, out)
    core.RUNS = add_live_window(core.RUNS, core.PASSES)
    if cache_file is not None:
        _startup_save(cache_file)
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
