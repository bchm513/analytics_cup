"""Space-creation analysis core — generated from notebooks/01_pipeline.ipynb by scripts/extract_core.py.
Do not edit by hand: change the notebook and regenerate. Module-level data (metas, events_all, mins, ep, RUNS, ...)
is filled in by spacecreation.loader.init()."""
from __future__ import annotations


import gzip

import os

import pickle

import shutil

import json

import math

import warnings

import zipfile

from dataclasses import dataclass, field

from types import SimpleNamespace

from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from matplotlib import animation

from scipy.cluster.hierarchy import fcluster, linkage

from scipy.interpolate import RegularGridInterpolator

from scipy.ndimage import gaussian_filter

from scipy.signal import savgol_filter

from scipy.spatial.distance import squareform

from scipy.stats import spearmanr

from sklearn.cluster import KMeans

from sklearn.decomposition import PCA

from sklearn.metrics import silhouette_score

from sklearn.model_selection import cross_val_score

from sklearn.neighbors import KNeighborsClassifier

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

OPP_HALF_ONLY = True

HALF_X = 0.0

VACATED_ONLY = True

VACATED_R = 8.0

QUICK_MATCHES = [1925299, 1996435]

FPS = 10

BUILDUP_PHASES = ("build_up", "create")

GRID_RES = 2.0

CF_BANDWIDTH = 7.0

CF_MIN_NEFF = 15.0

CF_LEAVE_ONE_OUT = True

TRAIN_STRIDE = 5

BASELINE_VERSION = "shape-v1"

MIN_SEP = 4.0

OCCUPIED_R = 5.0

PIPELINE_VERSION = "v_final"

ABNORMAL_MIN_M = 3.0

ABNORMAL_AHEAD_M = 2.0

STAND_OUT_ONLY = True

DEV_GROWTH_MIN = 1.0

EXPECTED_FROM_START = True

OFFSET_CARRY_MAX_M = 20.0

BEN_EXCLUDE_GROUPS = ("GK",)

CB_FINAL_THIRD_ONLY = True

KEEPER_BUFFER_M = 1.0

TEAMPLAY_JOIN_S = 1.0

TEAMPLAY_LEAD_S = 1.0

TEAMPLAY_BUFFER_S = 1.0

RUN_PRESET = "broad"

RUN_PRESETS = {
    "broad":  dict(speed=2.24, frames=7,  dist=0.0),   # 5 mph for 0.7 s (the v8 results)
    "strict": dict(speed=3.5,  frames=10, dist=5.0),   # about 7.8 mph for 1.0 s, covering at least 5 m
}

RUN_MIN_SPEED = RUN_PRESETS[RUN_PRESET]["speed"]

RUN_MIN_FRAMES = RUN_PRESETS[RUN_PRESET]["frames"]

RUN_MIN_DIST_M = RUN_PRESETS[RUN_PRESET]["dist"]

RUN_MAX_GAP = 2

RUN_MIN_BALL_DIST = 3.0

PIPELINE_VERSION = PIPELINE_VERSION + ("" if RUN_PRESET == "broad" else f"-{RUN_PRESET}")

DRAG_MIN_DISP = 1.5

DRAG_MIN_COS = 0.3

DRAG_MIN_DEV = 1.5

DRAG_MIN_SHARE = 0.4

DRAG_MAX_DIST_M = 20.0

CREATED_MAP_THRESHOLD = 0.15

OCCUPY_WINDOW = 30

PC_OPEN = 0.5

LEAD_CAP_S = 3.0

W_VISION, W_EXEC = 0.6, 0.4

MIN_TIP_MINUTES = 45.0

RANDOM_STATE = 7

def tracking_path(mid: int) -> Path:
    return DATA_DIR / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl"

def is_real_tracking(path: Path) -> bool:
    """Git LFS leaves a ~130-byte pointer file if the data was not pulled."""
    return path.exists() and path.stat().st_size > 10_000

def list_matches() -> list[int]:
    mids = sorted(int(p.name) for p in (DATA_DIR / "matches").iterdir() if p.is_dir() and p.name.isdigit())
    missing = [m for m in mids if not is_real_tracking(tracking_path(m))]
    if missing:
        print(f"{len(missing)} match(es) have no tracking (Git LFS pointer only): {missing}\n"
              "  -> run `git lfs pull` in the data repo to fetch them.")
    return [m for m in mids if m not in missing]

def load_events(mid: int) -> pd.DataFrame:
    de = pd.read_csv(DATA_DIR / "matches" / str(mid) / f"{mid}_dynamic_events.csv", low_memory=False)
    de["match_id"] = mid
    return de

def load_phases(mid: int) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "matches" / str(mid) / f"{mid}_phases_of_play.csv")

@dataclass
class MatchMeta:
    match_id: int
    pitch_length: float
    pitch_width: float
    home_id: int
    away_id: int
    team_names: dict
    players: pd.DataFrame          # player_id, name, team_id, role, position_group, minutes_tip, ...
    direction: dict                # (team_id, period) -> +1 attacks toward +x, -1 toward -x
    periods: list

ROLE_GROUP = {"GK": "GK", "LCB": "CB", "RCB": "CB", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
              "LDM": "DM", "RDM": "DM", "DM": "DM", "LM": "WM", "RM": "WM", "CM": "CM", "LCM": "CM", "RCM": "CM",
              "AM": "AM", "LW": "W", "RW": "W", "CF": "CF", "LF": "CF", "RF": "CF"}

DEFENDER_ROLES = {"LCB", "RCB", "CB", "LB", "RB", "LWB", "RWB"}

def load_meta(mid: int, events: pd.DataFrame | None = None) -> MatchMeta:
    m = json.load(open(DATA_DIR / "matches" / str(mid) / f"{mid}_match.json", encoding="utf-8"))
    rows = []
    for p in m["players"]:
        pt = p.get("playing_time") or {}
        tot = pt.get("total") or {}
        rows.append(dict(player_id=p["id"], name=p.get("short_name"), team_id=p["team_id"], number=p.get("number"),
                         role=p["player_role"]["acronym"], position_group=p["player_role"]["position_group"],
                         minutes=tot.get("minutes_played") or 0.0, minutes_tip=tot.get("minutes_tip") or 0.0,
                         minutes_otip=tot.get("minutes_otip") or 0.0))
    players = pd.DataFrame(rows)
    # Substitutes are listed with role "SUB": use the position SkillCorner assigns them in the events.
    if events is not None and (players.role == "SUB").any():
        modal = (events.dropna(subset=["player_id", "player_position"])
                 .groupby("player_id").player_position.agg(lambda s: s.mode().iat[0]))
        sub = players.role == "SUB"
        players.loc[sub, "role"] = players.loc[sub, "player_id"].map(modal).fillna("SUB")
    players["role_group"] = players.role.map(ROLE_GROUP).fillna("OTHER")

    home, away = m["home_team"]["id"], m["away_team"]["id"]
    direction = {}
    for i, side in enumerate(m["home_team_side"]):
        s = 1 if side == "left_to_right" else -1
        direction[(home, i + 1)], direction[(away, i + 1)] = s, -s
    return MatchMeta(mid, float(m["pitch_length"]), float(m["pitch_width"]), home, away,
                     {home: m["home_team"]["short_name"], away: m["away_team"]["short_name"]},
                     players, direction, [p["period"] for p in m["match_periods"]])

def check_direction(meta: MatchMeta, events: pd.DataFrame) -> pd.DataFrame:
    """Cross-check match.json playing direction against attacking_side in the events."""
    ev = (events.dropna(subset=["team_id", "attacking_side"])
          .groupby(["team_id", "period"]).attacking_side.agg(lambda s: s.mode().iat[0]).reset_index())
    ev["from_events"] = np.where(ev.attacking_side == "left_to_right", 1, -1)
    ev["from_match_json"] = [meta.direction.get((int(t), int(p))) for t, p in zip(ev.team_id, ev.period)]
    ev["agree"] = ev.from_events == ev.from_match_json
    return ev

@dataclass
class Tracking:
    match_id: int
    frames: np.ndarray        # (F,) frame ids
    period: np.ndarray        # (F,)
    ball: np.ndarray          # (F, 3)
    ball_det: np.ndarray      # (F,)
    poss_group: np.ndarray    # (F,) 'home team' / 'away team' / ''
    poss_player: np.ndarray   # (F,) player id or -1
    player_ids: np.ndarray    # (P,)
    team_ids: np.ndarray      # (P,)
    pos: np.ndarray           # (F, P, 2) raw coords
    det: np.ndarray           # (F, P) bool
    vel: np.ndarray = None    # (F, P, 2)
    poss_team: np.ndarray = None   # (F,) team id in possession (phases first, tracking fallback), -1 if none
    phase: np.ndarray = None       # (F,) SkillCorner in-possession phase type
    sign: np.ndarray = None        # (F,) +1/-1 to put the team in possession into the attacking frame
    direction: dict = None         # (team_id, period) -> +1/-1

    def idx(self, frame) -> np.ndarray:
        """Map frame id(s) to array index (-1 if the frame is not in the tracking)."""
        frame = np.asarray(frame)
        i = np.searchsorted(self.frames, frame)
        i = np.clip(i, 0, len(self.frames) - 1)
        return np.where(self.frames[i] == frame, i, -1)

def parse_tracking(mid: int, meta: MatchMeta) -> Tracking:
    cache = CACHE_DIR / f"{mid}_tracking.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return Tracking(mid, *(z[k] for k in ["frames", "period", "ball", "ball_det", "poss_group", "poss_player",
                                              "player_ids", "team_ids", "pos", "det"]))
    team_of = dict(zip(meta.players.player_id, meta.players.team_id))
    records = []
    with open(tracking_path(mid), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("period") is None or not r.get("player_data"):
                continue
            records.append(r)
    pids = sorted({p["player_id"] for r in records for p in r["player_data"] if p["player_id"] in team_of},
                  key=lambda p: (team_of[p], p))
    col = {p: i for i, p in enumerate(pids)}
    F, P = len(records), len(pids)
    pos = np.full((F, P, 2), np.nan, np.float32)
    det = np.zeros((F, P), bool)
    ball = np.full((F, 3), np.nan, np.float32)
    ball_det = np.zeros(F, bool)
    frames = np.empty(F, np.int64)
    period = np.empty(F, np.int8)
    poss_group = np.empty(F, object)
    poss_player = np.full(F, -1, np.int64)
    for i, r in enumerate(records):
        frames[i], period[i] = r["frame"], r["period"]
        b = r.get("ball_data") or {}
        if b.get("x") is not None:
            ball[i] = (b["x"], b["y"], b.get("z") or 0.0)
            ball_det[i] = bool(b.get("is_detected"))
        po = r.get("possession") or {}
        poss_group[i] = po.get("group") or ""
        poss_player[i] = po.get("player_id") or -1
        for p in r["player_data"]:
            j = col.get(p["player_id"])
            if j is not None and p.get("x") is not None:
                pos[i, j] = (p["x"], p["y"])
                det[i, j] = bool(p.get("is_detected"))
    order = np.argsort(frames)
    trk = Tracking(mid, frames[order], period[order], ball[order], ball_det[order], poss_group[order],
                   poss_player[order], np.array(pids), np.array([team_of[p] for p in pids]), pos[order], det[order])
    np.savez_compressed(cache, frames=trk.frames, period=trk.period, ball=trk.ball, ball_det=trk.ball_det,
                        poss_group=trk.poss_group, poss_player=trk.poss_player, player_ids=trk.player_ids,
                        team_ids=trk.team_ids, pos=trk.pos, det=trk.det)
    return trk

def contiguous_segments(valid: np.ndarray, frames: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b) where `valid` is True and frame ids are consecutive."""
    brk = np.r_[True, (np.diff(frames) != 1) | (valid[1:] != valid[:-1]), True]
    edges = np.flatnonzero(brk)
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if valid[a]]

def add_velocity(trk: Tracking, window: int = 7, max_speed: float = 12.0) -> None:
    vel = np.zeros_like(trk.pos)
    for j in range(trk.pos.shape[1]):
        ok = ~np.isnan(trk.pos[:, j, 0])
        for a, b in contiguous_segments(ok, trk.frames):
            if b - a >= window:
                for k in range(2):
                    vel[a:b, j, k] = savgol_filter(trk.pos[a:b, j, k], window, 2, deriv=1, delta=1 / FPS)
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    vel = np.where(speed > max_speed, vel / np.maximum(speed, 1e-9) * max_speed, vel)
    vel[np.isnan(trk.pos)] = np.nan
    trk.vel = vel

def add_context(trk: Tracking, meta: MatchMeta, phases: pd.DataFrame) -> None:
    """Possession team, phase type and attacking-frame sign for every frame."""
    F = len(trk.frames)
    poss_team = np.full(F, -1, np.int64)
    phase = np.full(F, "", object)
    for r in phases.itertuples():
        i0, i1 = np.searchsorted(trk.frames, [r.frame_start, r.frame_end + 1])
        poss_team[i0:i1] = r.team_in_possession_id
        phase[i0:i1] = r.team_in_possession_phase_type
    group_team = {"home team": meta.home_id, "away team": meta.away_id}
    fallback = np.array([group_team.get(g, -1) for g in trk.poss_group])
    poss_team = np.where(poss_team == -1, fallback, poss_team)
    sign = np.array([meta.direction.get((t, p), 1) if t != -1 else 1 for t, p in zip(poss_team, trk.period)])
    trk.poss_team, trk.phase, trk.sign, trk.direction = poss_team, phase, sign.astype(np.int8), meta.direction

def frame_state(trk: Tracking, i: int, team: int | None = None):
    """Positions/velocities at index i in the attacking frame of `team` (default: team in possession)."""
    team = trk.poss_team[i] if team is None else team
    s = trk.direction.get((int(team), int(trk.period[i])), 1)
    on = ~np.isnan(trk.pos[i, :, 0])
    att = on & (trk.team_ids == team)
    dfn = on & (trk.team_ids != team)
    P = trk.pos[i] * s
    V = np.nan_to_num(trk.vel[i] * s)
    return dict(att=np.flatnonzero(att), dfn=np.flatnonzero(dfn), pos=P, vel=V, ball=trk.ball[i, :2] * s,
                det=trk.det[i], sign=s)

def detection_audit(trk: Tracking, meta: MatchMeta) -> pd.DataFrame:
    role = dict(zip(meta.players.player_id, meta.players.role_group))
    on = ~np.isnan(trk.pos[..., 0])
    d_ball = np.linalg.norm(trk.pos - trk.ball[:, None, :2], axis=-1)
    rows = []
    for j, pid in enumerate(trk.player_ids):
        m = on[:, j]
        if not m.any():
            continue
        gk_far = np.nan
        if role.get(pid) == "GK":
            own_goal_x = -52.5 * meta.direction.get((trk.team_ids[j], 1), 1)  # period 1 reference
            per = trk.period[m]
            goal_x = np.where(per == 1, own_goal_x, -own_goal_x)
            far = np.abs(trk.ball[m, 0] - goal_x) > 52.5
            gk_far = trk.det[m, j][far].mean() if far.any() else np.nan
        rows.append(dict(match_id=trk.match_id, player_id=pid, role_group=role.get(pid, "OTHER"),
                         frames=int(m.sum()), detected=trk.det[m, j].mean(),
                         detected_near_ball=trk.det[m, j][d_ball[m, j] < 20].mean(),
                         detected_far_ball=trk.det[m, j][d_ball[m, j] >= 35].mean(),
                         gk_detected_ball_other_half=gk_far))
    return pd.DataFrame(rows)

@dataclass
class ValueSurface:
    xs: np.ndarray
    ys: np.ndarray
    z: np.ndarray       # (ny, nx)

    def __post_init__(self):
        self._f = RegularGridInterpolator((self.ys, self.xs), self.z, bounds_error=False, fill_value=None)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        q = np.c_[np.clip(xy[:, 1], self.ys[0], self.ys[-1]), np.clip(xy[:, 0], self.xs[0], self.xs[-1])]
        return np.maximum(self._f(q), 0.0)

def fit_value_surface(events: pd.DataFrame, length=105.0, width=68.0, res=1.0, sigma_m=4.0) -> ValueSurface:
    po = events[(events.event_type == "passing_option")].dropna(subset=["x_start", "y_start", "xthreat"])
    x = np.r_[po.x_start, po.x_start]
    y = np.r_[po.y_start, -po.y_start]           # mirror: the pitch is symmetric left/right
    v = np.r_[po.xthreat, po.xthreat]
    xs = np.arange(-length / 2 + res / 2, length / 2, res)
    ys = np.arange(-width / 2 + res / 2, width / 2, res)
    sx, _, _ = np.histogram2d(y, x, bins=[np.r_[ys - res / 2, ys[-1] + res / 2], np.r_[xs - res / 2, xs[-1] + res / 2]],
                              weights=v)
    n, _, _ = np.histogram2d(y, x, bins=[np.r_[ys - res / 2, ys[-1] + res / 2], np.r_[xs - res / 2, xs[-1] + res / 2]])
    s = sigma_m / res
    num, den = gaussian_filter(sx, s), gaussian_filter(n, s)
    z = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
    fallback = parametric_value(xs, ys) * np.nanmax(z)
    z = np.where(np.isnan(z), fallback, z)
    return ValueSurface(xs, ys, z)

def parametric_value(xs, ys, scale=18.0):
    X, Y = np.meshgrid(xs, ys)
    d = np.hypot(52.5 - X, Y)
    return np.exp(-d / scale)

@dataclass
class Grid:
    length: float
    width: float
    res: float = GRID_RES

    def __post_init__(self):
        self.nx, self.ny = int(round(self.length / self.res)), int(round(self.width / self.res))
        self.xs = -self.length / 2 + (np.arange(self.nx) + 0.5) * self.length / self.nx
        self.ys = -self.width / 2 + (np.arange(self.ny) + 0.5) * self.width / self.ny
        X, Y = np.meshgrid(self.xs, self.ys)
        self.points = np.c_[X.ravel(), Y.ravel()]
        self.cell_area = (self.length / self.nx) * (self.width / self.ny)

    def cell(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        ix = np.clip(np.floor((xy[:, 0] + self.length / 2) / (self.length / self.nx)), 0, self.nx - 1).astype(int)
        iy = np.clip(np.floor((xy[:, 1] + self.width / 2) / (self.width / self.ny)), 0, self.ny - 1).astype(int)
        return iy * self.nx + ix

def influence(xy: np.ndarray, vel: np.ndarray, ball: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N players, G points) influence, Fernández & Bornn (2018)."""
    if len(xy) == 0:
        return np.zeros((0, len(points)))
    d = np.linalg.norm(xy - ball, axis=1)
    R = np.clip(4.0 + d ** 3 / (18.0 ** 3 / 6.0), 4.0, 10.0)
    speed = np.linalg.norm(vel, axis=1)
    srat = np.clip((speed / 13.0) ** 2, 0.0, 0.95)
    th = np.arctan2(vel[:, 1], vel[:, 0])
    c, s = np.cos(th), np.sin(th)
    sx2, sy2 = ((R + R * srat) / 2) ** 2, ((R - R * srat) / 2) ** 2
    a, b, e = c * c * sx2 + s * s * sy2, c * s * (sx2 - sy2), s * s * sx2 + c * c * sy2
    det = a * e - b * b
    ia, ib, ie = e / det, -b / det, a / det
    mu = xy + 0.5 * vel
    dx = points[None, :, 0] - mu[:, None, 0]
    dy = points[None, :, 1] - mu[:, None, 1]
    q = ia[:, None] * dx * dx + 2 * ib[:, None] * dx * dy + ie[:, None] * dy * dy
    px, py = xy[:, 0] - mu[:, 0], xy[:, 1] - mu[:, 1]
    q0 = ia * px * px + 2 * ib * px * py + ie * py * py
    return np.exp(-0.5 * (q - q0[:, None]))

def pitch_control(att_xy, att_v, def_xy, def_v, ball, points) -> np.ndarray:
    ia = influence(att_xy, att_v, ball, points).sum(0)
    idf = influence(def_xy, def_v, ball, points).sum(0)
    return 1.0 / (1.0 + np.exp(-(ia - idf)))

def space_value(pc: np.ndarray, value: np.ndarray, cell_area: float) -> float:
    """Value-weighted attacking space (xT · m²)."""
    return float((pc * value).sum() * cell_area)

class ExpectedPositions:
    def __init__(self, length=105.0, width=68.0, step=5.0, bandwidth=CF_BANDWIDTH):
        self.gx = np.arange(-length / 2, length / 2 + 1e-6, step)
        self.gy = np.arange(-width / 2, width / 2 + 1e-6, step)
        G = np.stack(np.meshgrid(self.gx, self.gy), -1).reshape(-1, 2)
        self.G, self.h = G, bandwidth
        self.stats: dict = {}       # key -> {match_id: (3, ny*nx)}
        self.total: dict = {}

    def add(self, match_id, keys: list, ball: np.ndarray, pos: np.ndarray):
        keys_arr = pd.Series(keys)
        for key, idx in keys_arr.groupby(keys_arr, sort=False).groups.items():
            idx = np.asarray(idx)
            acc = np.zeros((3, len(self.G)))
            for c in range(0, len(idx), 4000):
                ii = idx[c:c + 4000]
                d2 = ((ball[ii, None, :] - self.G[None]) ** 2).sum(-1)
                W = np.exp(-d2 / (2 * self.h ** 2))
                acc[0] += W.sum(0)
                acc[1] += W.T @ pos[ii, 0]
                acc[2] += W.T @ pos[ii, 1]
            self.stats.setdefault(key, {})
            self.stats[key][match_id] = self.stats[key].get(match_id, 0) + acc

    def finalize(self):
        self.total = {k: sum(v.values()) for k, v in self.stats.items()}

    def _interp(self, arr, ball):
        ny, nx = len(self.gy), len(self.gx)
        f = RegularGridInterpolator((self.gy, self.gx), arr.reshape(ny, nx), bounds_error=False, fill_value=None)
        b = np.c_[np.clip(ball[:, 1], self.gy[0], self.gy[-1]), np.clip(ball[:, 0], self.gx[0], self.gx[-1])]
        return f(b)

    def predict(self, chain: list, ball: np.ndarray, exclude_match=None) -> tuple[np.ndarray, np.ndarray]:
        """Expected (x, y) and effective n for each ball location, walking down the fallback chain."""
        ball = np.atleast_2d(ball)
        out = np.full((len(ball), 2), np.nan)
        neff = np.zeros(len(ball))
        todo = np.ones(len(ball), bool)
        for key in chain:
            if key not in self.total or not todo.any():
                continue
            s = self.total[key]
            if exclude_match is not None and exclude_match in self.stats[key]:
                s = s - self.stats[key][exclude_match]
            w = self._interp(s[0], ball[todo])
            ok = w >= CF_MIN_NEFF
            if ok.any():
                sel = np.flatnonzero(todo)[ok]
                out[sel, 0] = self._interp(s[1], ball[sel]) / w[ok]
                out[sel, 1] = self._interp(s[2], ball[sel]) / w[ok]
                neff[sel] = w[ok]
                todo[sel] = False
        return out, neff

def phase_group(phase: str) -> str:
    if phase in ("build_up",):
        return "build_up"
    if phase in ("create",):
        return "create"
    return "other"

def key_chain(team, role, state, phase):
    pg = phase_group(phase)
    return [(team, role, state, pg), (team, role, state, "any"), ("ALL", role, state, pg), ("ALL", role, state, "any")]

def block_centre_others(pos, group, outfield):
    """For each player in `group`, the average position of his outfield teammates in `group`, excluding himself."""
    P = pos[group]
    ok = outfield & ~np.isnan(P[:, 0])
    tot, n = np.nansum(P[ok], axis=0), ok.sum()
    out = np.full((len(group), 2), np.nan)
    for k in range(len(group)):
        own = ok[k]
        m = n - (1 if own else 0)
        if m > 0:
            out[k] = (tot - (P[k] if own else 0)) / m
    return out

def accumulate_expected(ep: ExpectedPositions, trk: Tracking, meta: MatchMeta):
    """Fit samples are each player's OFFSET from the center of his outfield teammates (not his absolute position), so
    an expected spot moves with the team's block and keeps each role's place within it."""
    role = dict(zip(meta.players.player_id, meta.players.role))
    idx = np.flatnonzero((trk.poss_team != -1) & ~np.isnan(trk.ball[:, 0]))[::TRAIN_STRIDE]
    keys, balls, poss = [], [], []
    for i in idx:
        st = frame_state(trk, i)
        pg = phase_group(trk.phase[i])
        for group, state in ((st["att"], "in"), (st["dfn"], "out")):
            outfield = np.array([role.get(trk.player_ids[j]) != "GK" for j in group])
            centers = block_centre_others(st["pos"], group, outfield)
            for k, j in enumerate(group):
                if np.isnan(centers[k, 0]) or np.isnan(st["pos"][j, 0]):
                    continue
                r, t = role.get(trk.player_ids[j], "OTHER"), trk.team_ids[j]
                for key in ((t, r, state, pg), (t, r, state, "any"), ("ALL", r, state, pg), ("ALL", r, state, "any")):
                    keys.append(key)
                    balls.append(st["ball"])
                    poss.append(st["pos"][j] - centers[k])
    ep.add(trk.match_id, keys, np.array(balls), np.array(poss))

from scipy.ndimage import binary_closing

N_PATH = 10

CARRY_MIN_FRAMES = 5

CARRY_MIN_DIST = 3.0

def resample_path(path: np.ndarray, n: int = N_PATH) -> np.ndarray:
    t = np.linspace(0, 1, len(path))
    tt = np.linspace(0, 1, n)
    return np.c_[np.interp(tt, t, path[:, 0]), np.interp(tt, t, path[:, 1])]

def possession_mask(trk: Tracking, events: pd.DataFrame) -> np.ndarray:
    """(F, P) True while a player is on the ball, from SkillCorner player_possession windows."""
    mask = np.zeros(trk.pos.shape[:2], bool)
    col = {p: j for j, p in enumerate(trk.player_ids)}
    pp = events[events.event_type == "player_possession"]
    for r in pp.itertuples():
        j = col.get(r.player_id)
        if j is not None:
            i0, i1 = np.searchsorted(trk.frames, [r.frame_start, r.frame_end + 1])
            mask[i0:i1, j] = True
    return mask

def _movement_record(trk, role, j, a, b, kind, speed, **extra) -> dict:
    pid = trk.player_ids[j]
    s = trk.sign[a]
    path = trk.pos[a:b, j] * s
    d = path[-1] - path[0]
    return dict(match_id=trk.match_id, player_id=pid, team_id=trk.team_ids[j], role=role.get(pid, "OTHER"),
                kind=kind, idx_start=a, idx_end=b - 1, frame_start=int(trk.frames[a]), frame_end=int(trk.frames[b - 1]),
                period=int(trk.period[a]), phase=trk.phase[a],
                x_start=path[0, 0], y_start=path[0, 1], x_end=path[-1, 0], y_end=path[-1, 1],
                dx=d[0], dy=d[1], distance=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                angle=float(np.degrees(np.arctan2(d[1], d[0]))),
                speed_avg=float(speed[a:b, j].mean()), runner_detected=float(trk.det[a:b, j].mean()),
                path=resample_path(path - path[0]), **extra)

def detect_runs(trk: Tracking, meta: MatchMeta, onball: np.ndarray) -> list[dict]:
    """Off-ball runs: sustained speed, team in possession, never on the ball during the run."""
    role = dict(zip(meta.players.player_id, meta.players.role))
    speed = np.linalg.norm(trk.vel, axis=-1)
    dball = np.linalg.norm(trk.pos - trk.ball[:, None, :2], axis=-1)
    rows = []
    for j, pid in enumerate(trk.player_ids):
        in_poss = trk.poss_team == trk.team_ids[j]
        off_ball = ~onball[:, j] & (trk.poss_player != pid) & (np.nan_to_num(dball[:, j], nan=0) >= RUN_MIN_BALL_DIST)
        moving = np.nan_to_num(speed[:, j]) >= RUN_MIN_SPEED
        moving = binary_closing(moving & off_ball, structure=np.ones(RUN_MAX_GAP + 1)) & off_ball & in_poss
        for a, b in contiguous_segments(moving, trk.frames):
            if b - a >= RUN_MIN_FRAMES and not np.isnan(trk.pos[a:b, j, 0]).any() \
                    and np.linalg.norm(trk.pos[b - 1, j] - trk.pos[a, j]) >= RUN_MIN_DIST_M:
                rows.append(_movement_record(trk, role, j, a, b, "off_ball", speed))
    return rows

def detect_carries(trk: Tracking, meta: MatchMeta, events: pd.DataFrame) -> list[dict]:
    """On-ball carries: SkillCorner possessions flagged as carries that cover real ground."""
    role = dict(zip(meta.players.player_id, meta.players.role))
    speed = np.linalg.norm(trk.vel, axis=-1)
    col = {p: j for j, p in enumerate(trk.player_ids)}
    pp = events[(events.event_type == "player_possession") & (events.carry == True)]
    rows = []
    for r in pp.itertuples():
        j = col.get(r.player_id)
        a, b = np.searchsorted(trk.frames, [r.frame_start, r.frame_end + 1])
        if j is None or b - a < CARRY_MIN_FRAMES or np.isnan(trk.pos[a:b, j, 0]).any():
            continue
        if trk.poss_team[a] != trk.team_ids[j] or (np.diff(trk.frames[a:b]) != 1).any():
            continue
        rec = _movement_record(trk, role, j, a, b, "carry", speed, sk_possession_id=r.event_id,
                               carry_end=r.end_type)
        if rec["distance"] >= CARRY_MIN_DIST:
            rows.append(rec)
    return rows

def detect_movements(trk: Tracking, meta: MatchMeta, events: pd.DataFrame) -> pd.DataFrame:
    onball = possession_mask(trk, events)
    df = pd.DataFrame(detect_runs(trk, meta, onball) + detect_carries(trk, meta, events))
    if len(df):                                   # keepers are never part of the drawing scheme
        df = df[df.role != "GK"]
    return df.reset_index(drop=True)

def match_sk_runs(runs: pd.DataFrame, events: pd.DataFrame, min_iou: float = 0.3) -> pd.DataFrame:
    """Attach SkillCorner off-ball run labels to off-ball runs (carries are left unmatched)."""
    sk = events[events.event_type == "off_ball_run"]
    cols = ["event_id", "event_subtype", "dangerous", "xthreat", "targeted", "received"]
    out = runs.copy()
    for c in cols:
        out["sk_" + c] = None
    out["sk_iou"] = 0.0
    by_player = {p: g for p, g in sk.groupby("player_id")}
    for i, r in out[out.kind == "off_ball"].iterrows():
        g = by_player.get(r.player_id)
        if g is None:
            continue
        inter = (np.minimum(g.frame_end, r.frame_end) - np.maximum(g.frame_start, r.frame_start) + 1).clip(lower=0)
        union = (np.maximum(g.frame_end, r.frame_end) - np.minimum(g.frame_start, r.frame_start) + 1)
        iou = inter / union
        k = iou.values.argmax()
        if iou.iat[k] >= min_iou:
            out.at[i, "sk_iou"] = float(iou.iat[k])
            for c in cols:
                out.at[i, "sk_" + c] = g[c].iat[k]
    return out

DRAW_MIN_CLOSE = 2.0

DRAW_MAX_DIST = 12.0

@dataclass
class MatchContext:
    trk: Tracking
    meta: MatchMeta
    grid: Grid
    value_grid: np.ndarray
    ep: ExpectedPositions
    role: dict
    exclude: int | None
    coarse: Grid = None
    created_maps: dict = field(default_factory=dict)   # run index -> (idx_end, team, player_id, map)

    def expected(self, cols, state, ball, phase, pos):
        """Expected spot of each player in cols, given everyone's actual positions `pos` (attacking frame) at that
        moment: the center of his outfield teammates plus his role's usual offset from it (given ball and phase),
        then pushed at least MIN_SEP away from any teammate so no two players are expected in the same place."""
        cols = list(cols)
        out = np.full((len(cols), 2), np.nan)
        if not cols:
            return out
        tids = self.trk.team_ids
        on = ~np.isnan(pos[:, 0])
        outfield = np.array([self.role.get(p) != "GK" for p in self.trk.player_ids])
        for k, j in enumerate(cols):
            mates = np.flatnonzero(on & (tids == tids[j]) & outfield & (np.arange(len(tids)) != j))
            if not len(mates):
                continue
            chain = key_chain(tids[j], self.role.get(self.trk.player_ids[j], "OTHER"), state, phase)
            off = self.ep.predict(chain, ball[None], self.exclude)[0][0]
            out[k] = pos[mates].mean(0) + off
        for k, j in enumerate(cols):                 # separation from teammates' actual positions
            if np.isnan(out[k, 0]):
                continue
            mates = np.flatnonzero(on & (tids == tids[j]) & (np.arange(len(tids)) != j))
            for _ in range(4):
                d = np.linalg.norm(pos[mates] - out[k], axis=1)
                if not len(d) or d.min() >= MIN_SEP:
                    break
                m = int(np.argmin(d))
                v = out[k] - pos[mates[m]]
                n = np.linalg.norm(v)
                v = v / n if n > 1e-6 else np.array([-1.0, 0.0])
                out[k] = pos[mates[m]] + v * MIN_SEP
        return out

def keeper_mask(ctx: MatchContext, st: dict) -> np.ndarray:
    """1 everywhere except behind the defending keeper (between him and his goal line, minus KEEPER_BUFFER_M):
    space there is never something a team can use."""
    trk, pts = ctx.trk, ctx.grid.points
    gk = [k for k in st["dfn"] if ctx.role.get(trk.player_ids[k]) == "GK" and not np.isnan(st["pos"][k, 0])]
    if not gk:
        return np.ones(len(pts))
    return (pts[:, 0] < st["pos"][gk[0], 0] - KEEPER_BUFFER_M).astype(float)

def coarse_sample(ctx: MatchContext, m: np.ndarray) -> np.ndarray:
    return m[ctx.grid.cell(ctx.coarse.points)]

PITCH_HALF_W = 34.0

def on_pitch(xy):
    """Keep expected spots on the pitch: an offset carried from the start can otherwise push one past a line
    (review set 8, R22)."""
    lim = np.array([52.5, PITCH_HALF_W])
    return np.clip(xy, -lim, lim)

def start_offset(ctx, cols, a, team):
    """Each defender's offset from his expected spot when the movement began (attacking frame), capped at
    OFFSET_CARRY_MAX_M; zero when EXPECTED_FROM_START is off or the spot is unknown. Added to the expected spot at
    any later frame, it gives where he would have been had the movement not happened: still as far off his spot as
    he already was, so a defender who was out of position before the draw is not credited as pulled."""
    cols = np.asarray(cols, int)
    off = np.zeros((len(cols), 2))
    if not EXPECTED_FROM_START or not len(cols):
        return off
    trk = ctx.trk
    st0 = frame_state(trk, a, team)
    E0 = ctx.expected(cols, "out", st0["ball"], trk.phase[a], st0["pos"])
    off = st0["pos"][cols] - E0
    off[np.isnan(off).any(1)] = 0.0
    n = np.linalg.norm(off, axis=1, keepdims=True)
    return np.where(n > OFFSET_CARRY_MAX_M, off * OFFSET_CARRY_MAX_M / np.maximum(n, 1e-9), off)

def expected_from_start(ctx, cols, i, team, a, st=None):
    """Expected spots at frame i plus each defender's offset at the movement's start frame a (see start_offset)."""
    trk = ctx.trk
    st = st or frame_state(trk, i, team)
    E = ctx.expected(cols, "out", st["ball"], trk.phase[i], st["pos"]) if len(cols) else np.zeros((0, 2))
    return on_pitch(E + start_offset(ctx, cols, a, team)) if len(cols) else E

def score_run(ctx: MatchContext, run) -> dict:
    trk, pts = ctx.trk, ctx.grid.points
    a, e = int(run.idx_start), int(run.idx_end)
    j = int(np.flatnonzero(trk.player_ids == run.player_id)[0])
    st = frame_state(trk, e, run.team_id)
    att = np.array([k for k in st["att"] if k != j])
    dfn = st["dfn"]
    P, V, ball = st["pos"], st["vel"], st["ball"]
    E_shape = ctx.expected(dfn, "out", ball, trk.phase[e], P)     # the team's shape, for the baseline below
    # Where each defender would have been: his expected spot, carrying the offset he already had at the start
    E = on_pitch(E_shape + start_offset(ctx, dfn, a, run.team_id))

    # Which defenders did the run drag?
    s = st["sign"]
    A = trk.pos[a:e + 1][:, st["att"]] * s
    D = trk.pos[a:e + 1][:, dfn] * s
    dist = np.linalg.norm(D[:, :, None, :] - A[:, None, :, :], axis=-1)
    nearest = np.nanargmin(np.where(np.isnan(dist), np.inf, dist), axis=2)
    runner_pos = int(np.flatnonzero(st["att"] == j)[0])
    share = (nearest == runner_pos).mean(0)
    # Movement relative to each team's own shift. When a whole team pushes up and the other drops, everyone moves
    # but nobody moves *differently*: those movements are not dragging. Shift = change in the center of the team's
    # outfield players (excluding the player himself).
    P0 = trk.pos[a] * s

    def outfield(cols):
        return np.array([k for k in cols if ctx.role.get(trk.player_ids[k]) != "GK"], int)

    def shift_without(cols, k):
        ok = [c for c in outfield(cols) if c != k and not np.isnan(P0[c, 0]) and not np.isnan(P[c, 0])]
        return (P[ok].mean(0) - P0[ok].mean(0)) if ok else np.zeros(2)

    rel_run = (P[j] - P0[j]) - shift_without(st["att"], j)
    # ...and he has to get ahead of his team in his own direction of travel: when the whole team surges, a player
    # who runs with it (or a step behind) shows a large relative movement without moving differently at all
    own = P[j] - P0[j]
    ahead = float(rel_run @ own / (np.linalg.norm(own) + 1e-9))
    abnormal = bool(np.linalg.norm(rel_run) >= ABNORMAL_MIN_M and ahead >= ABNORMAL_AHEAD_M)
    rel_def = np.array([(P[k] - P0[k]) - shift_without(dfn, k) for k in dfn]) if len(dfn) else np.zeros((0, 2))
    cos = (rel_def @ rel_run) / (np.linalg.norm(rel_def, axis=1) * np.linalg.norm(rel_run) + 1e-9)
    moved = np.linalg.norm(rel_def, axis=1) >= DRAG_MIN_DISP          # moved differently from his own line
    # Out of shape: far enough from where he would have been (carrying any offset he already had when the movement
    # began, so a defender who was already out of position, or had swapped sides, isn't credited for it)...
    dev = np.linalg.norm(P[dfn] - E, axis=1)
    # ...and further from his own spot than when the movement began (moving back toward it is not being pulled)
    st0 = frame_state(trk, a, run.team_id)
    E0 = ctx.expected(dfn, "out", st0["ball"], trk.phase[a], P0)
    dev0 = np.linalg.norm(P0[dfn] - E0, axis=1)
    grew = np.nan_to_num(np.linalg.norm(P[dfn] - E_shape, axis=1) - dev0, nan=0.0) >= DEV_GROWTH_MIN
    out_of_shape = (dev >= DRAG_MIN_DEV) & ~np.isnan(E[:, 0]) & grew
    if run.kind == "carry":
        # A carrier *draws* defenders: they close him down rather than follow his path.
        d0 = np.linalg.norm(D[0] - A[0, runner_pos], axis=1)
        d1 = np.linalg.norm(D[-1] - A[-1, runner_pos], axis=1)
        drawn = ((d0 - d1) >= DRAW_MIN_CLOSE) & (d1 <= DRAW_MAX_DIST)
        dragged = (drawn | (share >= DRAG_MIN_SHARE)) & moved & out_of_shape
    else:
        # An off-ball runner *drags* defenders: they track him and move with him (relative to their own teams).
        close = np.nanmean(dist[:, :, runner_pos], axis=0) <= DRAG_MAX_DIST_M   # stayed near enough to be pulled
        dragged = (share >= DRAG_MIN_SHARE) & moved & (cos >= DRAG_MIN_COS) & out_of_shape & close
    if not abnormal:                     # moving with his team is not trying to make space: nobody is credited
        dragged = np.zeros(len(dfn), bool)

    # Being pulled by the run is not enough: if another defender now stands where this one should have been, the
    # spot is still held and the run opened no space there. Those defenders are not credited.
    covered_drag = np.zeros(len(dfn), bool)
    for k in np.flatnonzero(dragged):
        others = np.delete(P[dfn], k, axis=0)
        others = others[~np.isnan(others[:, 0])]
        if len(others) and np.linalg.norm(others - E[k], axis=1).min() < OCCUPIED_R:
            covered_drag[k] = True
    dragged = dragged & ~covered_drag
    # Optional (off until the final rescore): a defender who closed down the ball, or who simply didn't track back
    # while his spot moved away from him, wasn't pulled by this movement.
    if PULL_RULES_IN_SCORING and dragged.any():
        car = ball_carrier(st, trk)
        car_col = None if car is None or car == int(run.player_id) else int(np.flatnonzero(trk.player_ids == car)[0])
        others = [c for c in outfield(st["att"]) if c not in (j, car_col)] if OTHER_PULL_RULE else []
        for k in np.flatnonzero(dragged):
            _, kind = attribute_pull(ctx, run.team_id, int(dfn[k]), [j], a, e, car_col, others)
            if kind in ("left", "ball", "other"):
                dragged[k] = False
    # Keepers are never part of the drawing scheme
    dragged = dragged & np.array([ctx.role.get(trk.player_ids[k]) != "GK" for k in dfn], bool)

    def pc_with(def_xy, def_v):
        return pitch_control(P[att], V[att], def_xy, def_v, ball, pts)

    Dxy, Dv = P[dfn].copy(), V[dfn].copy()
    pc_actual = pc_with(Dxy, Dv)
    Dr, Dvr = Dxy.copy(), Dv.copy()
    Dr[dragged], Dvr[dragged] = E[dragged], 0.0
    pc_drag = pc_with(Dr, Dvr)
    Da, Dva = np.where(np.isnan(E_shape), Dxy, E_shape), np.zeros_like(Dv)
    pc_all = pc_with(Da, Dva)
    # Only count space teammates can actually reach: weight value by teammates' combined influence
    team_use = 1 - np.exp(-influence(P[att], V[att], ball, pts).sum(0))
    vg, ca = ctx.value_grid * team_use, ctx.grid.cell_area
    v_actual, v_drag, v_all = space_value(pc_actual, vg, ca), space_value(pc_drag, vg, ca), space_value(pc_all, vg, ca)
    created_map = (pc_actual - pc_drag) * keeper_mask(ctx, st)     # never space behind the keeper

    # Naive comparison: change in teammates' space from run start to run end
    st0 = frame_state(trk, a, run.team_id)
    att0 = np.array([k for k in st0["att"] if k != j])
    use0 = 1 - np.exp(-influence(st0["pos"][att0], st0["vel"][att0], st0["ball"], pts).sum(0))
    v_start = space_value(pitch_control(st0["pos"][att0], st0["vel"][att0], st0["pos"][st0["dfn"]],
                                        st0["vel"][st0["dfn"]], st0["ball"], pts), ctx.value_grid * use0, ca)

    # Attacking-only lens: space the runner vacates vs his own expected spot, usable by teammates
    Er = ctx.expected([j], "in", ball, trk.phase[e], P)[0]
    if np.isnan(Er[0]):
        vacated = np.zeros(len(pts))
    else:
        i_exp = influence(Er[None], np.zeros((1, 2)), ball, pts)[0]
        i_act = influence(P[[j]], V[[j]], ball, pts)[0]
        vacated = np.clip(i_exp - i_act, 0, None) * team_use
    attack_only_value = float((vacated * ctx.value_grid).sum() * ca)
    ideal = pts[np.argmax(vacated * ctx.value_grid)] if vacated.any() else np.array([np.nan, np.nan])

    pos_mass = np.clip(created_map, 0, None) * vg
    centroid = (pos_mass[:, None] * pts).sum(0) / pos_mass.sum() if pos_mass.sum() > 0 else np.array([np.nan] * 2)
    ctx.created_maps[run.Index] = (e, run.team_id, run.player_id, created_map.astype(np.float32))
    # gross: what the pull opened; lost: what the pulled defenders cover that they wouldn't have (gross - lost = created)
    _d = pc_actual - pc_drag
    created_gross = float((np.clip(_d, 0, None) * vg).sum() * ca)
    created_lost = float((np.clip(-_d, 0, None) * vg).sum() * ca)
    return dict(created=v_actual - v_drag, created_gross=created_gross, created_lost=created_lost,
                conceded=v_drag - v_all, baseline=v_all, v_actual=v_actual,
                naive_change=v_actual - v_start, n_dragged=int(dragged.sum()), abnormal=abnormal,
                rel_move_m=float(np.linalg.norm(rel_run)),
                n_dragged_covered=int(covered_drag.sum()),
                dragged_ids=list(trk.player_ids[dfn][dragged]),
                dragged_detected=float(st["det"][dfn][dragged].mean()) if dragged.any() else np.nan,
                created_area_m2=float((created_map > CREATED_MAP_THRESHOLD).sum() * ca),
                created_cx=centroid[0], created_cy=centroid[1],
                attack_only_value=attack_only_value, ideal_x=ideal[0], ideal_y=ideal[1],
                defence_map=coarse_sample(ctx, np.clip(created_map, 0, None) * vg).astype(np.float32),
                attack_map=coarse_sample(ctx, vacated * ctx.value_grid).astype(np.float32))

CARRIER_R_M = 2.0

ATTRIBUTE_PULLS = True

ATTR_MIN_FRAMES = 5

ATTR_DIST_M = 10.0

ATTR_MAX_M = 25.0

LEFT_SHARE = 0.35

LEFT_MAX_MOVE_M = 2.0

PULL_RULES_IN_SCORING = True

OTHER_PULL_RULE = False

OTHER_PULL_MARGIN = 1.25

OTHER_MIN_MOVE_M = 2.0

def ball_carrier(st, trk):
    """The attacker on the ball (closest to it, within CARRIER_R_M), or None."""
    P, ball = st["pos"], st["ball"]
    if not len(st["att"]) or np.isnan(ball).any():
        return None
    d = np.linalg.norm(P[st["att"]] - ball, axis=1)
    k = int(np.nanargmin(d))
    return int(trk.player_ids[st["att"][k]]) if d[k] <= CARRIER_R_M else None

def attribute_pull(ctx, team, d_col, cand_cols, w0, i, carrier_col=None, other_cols=()):
    """Who (if anyone) pulled defender d_col between frames w0 and i, judged from how he moved.
    Returns (player_id or None, kind): kind "pulled" (a mover's movement explains it), "ball" (he moved to press the
    ball: credited to the player on the ball), "left" (he didn't track back: his spot moved away from him more than
    he moved away from it, so nobody pulled him) or "none" (no candidate within ATTR_MAX_M moved in a way that
    explains it). Candidates are scored by how well their own movement lines up with
    the defender's (relative to each team's shift) and how close they stayed to him.
    other_cols: other attackers (not movers) to test too. If one of them, having moved at least OTHER_MIN_MOVE_M
    himself, explains the defender's movement OTHER_PULL_MARGIN times better than the best candidate, kind is
    "other" and the player is that teammate: someone else pulled him."""
    trk = ctx.trk
    if i - w0 < ATTR_MIN_FRAMES:
        return None, "pulled"
    s0, s1 = frame_state(trk, w0, team), frame_state(trk, i, team)
    P0, P1 = s0["pos"], s1["pos"]
    if np.isnan(P0[d_col, 0]) or np.isnan(P1[d_col, 0]):
        return None, "pulled"

    def shift(cols, skip):
        ok = [c for c in cols if c != skip and ctx.role.get(trk.player_ids[c]) != "GK"
              and not np.isnan(P0[c, 0]) and not np.isnan(P1[c, 0])]
        return (P1[ok].mean(0) - P0[ok].mean(0)) if ok else np.zeros(2)

    disp = (P1[d_col] - P0[d_col]) - shift(s1["dfn"], d_col)            # how he moved, beyond his team's shift
    E0 = ctx.expected([d_col], "out", s0["ball"], trk.phase[w0], P0)[0]
    E1 = ctx.expected([d_col], "out", s1["ball"], trk.phase[i], P1)[0]
    if np.isnan(E0[0]) or np.isnan(E1[0]):
        return None, "pulled"
    grow = (P1[d_col] - E1) - (P0[d_col] - E0)                           # how much further from his spot he got
    if np.linalg.norm(grow) > 1e-6:
        own = float((P1[d_col] - P0[d_col]) @ grow / (grow @ grow))      # share of that he made himself
        if own < LEFT_SHARE and np.linalg.norm(disp) < LEFT_MAX_MOVE_M:   # ...and he barely moved himself
            return None, "left"
    seg = trk.pos[w0:i + 1] * s1["sign"]
    best, best_score, kind = None, 0.0, "pulled"
    for c in list(cand_cols) + ([carrier_col] if carrier_col is not None else []):
        if c is None or np.isnan(P0[c, 0]) or np.isnan(P1[c, 0]):
            continue
        if c == carrier_col:                                               # pressing: moving toward the ball
            to = s1["ball"] - P0[d_col]
            dist = float(np.nanmean(np.linalg.norm(seg[:, d_col] - seg[:, c], axis=1)))
        else:
            to = (P1[c] - P0[c]) - shift(s1["att"], c)
            dist = float(np.nanmean(np.linalg.norm(seg[:, d_col] - seg[:, c], axis=1)))
        if dist > ATTR_MAX_M:                                             # too far away to be the reason
            continue
        cos = float(disp @ to / (np.linalg.norm(disp) * np.linalg.norm(to) + 1e-9))
        score = max(cos, 0.0) * np.exp(-dist / ATTR_DIST_M)
        if score > best_score:
            best, best_score = c, score
            kind = "ball" if c == carrier_col else "pulled"
    o_best, o_score = None, 0.0
    for c in other_cols:
        if c is None or c in cand_cols or c == carrier_col or np.isnan(P0[c, 0]) or np.isnan(P1[c, 0]):
            continue
        to = (P1[c] - P0[c]) - shift(s1["att"], c)
        if np.linalg.norm(to) < OTHER_MIN_MOVE_M:                          # standing still explains nothing
            continue
        dist = float(np.nanmean(np.linalg.norm(seg[:, d_col] - seg[:, c], axis=1)))
        if dist > ATTR_MAX_M:
            continue
        cos = float(disp @ to / (np.linalg.norm(disp) * np.linalg.norm(to) + 1e-9))
        score = max(cos, 0.0) * np.exp(-dist / ATTR_DIST_M)
        if score > o_score:
            o_best, o_score = c, score
    if o_best is not None and o_score > OTHER_PULL_MARGIN * best_score:   # a teammate explains it better
        return int(trk.player_ids[o_best]), "other"
    if best is None:                       # nobody close by moved in a way that explains it
        return None, "none"
    return int(trk.player_ids[best]), kind

def score_occupation(ctx: MatchContext, events: pd.DataFrame) -> pd.DataFrame:
    trk = ctx.trk
    po = events[events.event_type == "passing_option"].copy()
    po["frame"] = po.peak_passing_option_frame.fillna(po.frame_start).astype(int)
    po["idx"] = trk.idx(po.frame.values)
    po = po[po.idx >= 0]
    maps = pd.DataFrame([(k, v[0], v[1], v[2]) for k, v in ctx.created_maps.items()],
                        columns=["run", "idx_end", "team_id", "player_id"])
    rows = []
    for r in po.itertuples():
        cols = np.flatnonzero(trk.player_ids == r.player_id)
        if len(cols) == 0 or trk.poss_team[r.idx] != r.team_id:
            continue
        j = cols[0]
        st = frame_state(trk, r.idx, r.team_id)
        q = st["pos"][j]
        if np.isnan(q[0]):
            continue
        cand = maps[(maps.team_id == r.team_id) & (maps.player_id != r.player_id)
                    & (maps.idx_end <= r.idx) & (maps.idx_end >= r.idx - OCCUPY_WINDOW)]
        cell = ctx.grid.cell(q)[0]
        contrib = np.array([max(ctx.created_maps[k][3][cell], 0.0) for k in cand.run]) if len(cand) else np.zeros(0)
        total = float(contrib.sum())
        best = cand.iloc[int(contrib.argmax())] if len(cand) and total > 0 else None
        rows.append(dict(match_id=trk.match_id, event_id=r.event_id, player_id=r.player_id, team_id=r.team_id,
                         frame=r.frame, phase=trk.phase[r.idx], x=q[0], y=q[1],
                         created_here=total, in_created_space=total >= CREATED_MAP_THRESHOLD,
                         occupy_value=total * float(ctx.value_grid[cell]),
                         latency_s=(r.idx - best.idx_end) / FPS if best is not None else np.nan,
                         creator_id=best.player_id if best is not None else None,
                         arrival_speed=float(np.linalg.norm(st["vel"][j])), detected=bool(st["det"][j]),
                         targeted=r.targeted, received=r.received, sk_xthreat=r.xthreat, sk_dangerous=r.dangerous))
    return pd.DataFrame(rows)

def pc_series_at_point(trk: Tracking, idxs: np.ndarray, team: int, point: np.ndarray) -> np.ndarray:
    out = np.full(len(idxs), np.nan)
    for k, i in enumerate(idxs):
        st = frame_state(trk, i, team)
        out[k] = pitch_control(st["pos"][st["att"]], st["vel"][st["att"]], st["pos"][st["dfn"]],
                               st["vel"][st["dfn"]], st["ball"], point[None])[0]
    return out

def score_passes(ctx: MatchContext, events: pd.DataFrame) -> pd.DataFrame:
    trk, pts = ctx.trk, ctx.grid.points
    pp = events[events.event_type == "player_possession"].sort_values("frame_start")
    passes = pp[(pp.end_type == "pass") & pp.player_targeted_id.notna()]
    starts = pp[["player_id", "frame_start"]]
    maps = [(v[0], v[1], v[3]) for v in ctx.created_maps.values()]
    rows = []
    for r in passes.itertuples():
        i_pass = trk.idx(r.frame_end)
        if i_pass < 0:
            continue
        tgt = int(r.player_targeted_id)
        nxt = starts[(starts.player_id == tgt) & (starts.frame_start > r.frame_end)
                     & (starts.frame_start <= r.frame_end + 60)]
        if r.pass_outcome == "successful" and len(nxt):
            f_rec = int(nxt.frame_start.iat[0])
        else:
            dist = r.pass_distance if pd.notna(r.pass_distance) else 15.0
            f_rec = int(r.frame_end + FPS * np.clip(dist / 15.0, 0.3, 3.0))
        i_rec = trk.idx(f_rec)
        cols = np.flatnonzero(trk.player_ids == tgt)
        if i_rec < 0 or len(cols) == 0:
            continue
        st_rec = frame_state(trk, i_rec, r.team_id)
        L = st_rec["pos"][cols[0]]
        if np.isnan(L[0]):
            continue
        i0 = max(i_pass - 3 * FPS, 0)
        idxs = np.arange(i0, i_rec + 1)
        idxs = idxs[trk.period[idxs] == trk.period[i_pass]]
        if len(idxs) == 0:
            continue
        pcs = pc_series_at_point(trk, idxs, r.team_id, L)
        if pcs[-1] >= PC_OPEN:
            closed = np.flatnonzero(pcs < PC_OPEN)
            k_open = closed[-1] + 1 if len(closed) else 0
            lead = (idxs[k_open] - i_pass) / FPS
        else:
            lead = np.nan
        cell = ctx.grid.cell(L)[0]
        val = float(ctx.value_grid[cell])
        created = sum(max(m[cell], 0) for ie, t, m in maps if t == r.team_id and i_pass - 20 <= ie <= i_rec)
        pc_rec = pitch_control(st_rec["pos"][st_rec["att"]], st_rec["vel"][st_rec["att"]], st_rec["pos"][st_rec["dfn"]],
                               st_rec["vel"][st_rec["dfn"]], st_rec["ball"], pts)
        near = np.linalg.norm(pts - L, axis=1) <= 8.0
        best = pts[near][np.argmax((pc_rec * ctx.value_grid)[near])]
        miss = float(np.linalg.norm(best - L))
        vision = val * np.clip(lead, 0, LEAD_CAP_S) / LEAD_CAP_S if pd.notna(lead) else 0.0
        rows.append(dict(match_id=trk.match_id, event_id=r.event_id, player_id=r.player_id, team_id=r.team_id,
                         target_id=tgt, frame_pass=int(r.frame_end), frame_rec=f_rec, phase=trk.phase[i_pass],
                         target_x=L[0], target_y=L[1], target_value=val, lead_s=lead, opened=pd.notna(lead),
                         into_created_space=created >= CREATED_MAP_THRESHOLD,
                         sk_dangerous=r.player_targeted_dangerous, sk_line_break=pd.notna(r.furthest_line_break),
                         completed=r.pass_outcome == "successful", precision_m=miss, precision=np.exp(-miss / 5.0),
                         vision_credit=vision, high_pass=r.high_pass, pass_range=r.pass_range,
                         sk_option_event=r.targeted_passing_option_event_id,
                         detected_target=bool(st_rec["det"][cols[0]])))
    return pd.DataFrame(rows)

def back_line(st, trk, role):
    out = [k for k in st["dfn"] if role.get(trk.player_ids[k]) in DEFENDER_ROLES]
    if len(out) < 3:
        outfield = [k for k in st["dfn"] if role.get(trk.player_ids[k]) != "GK"]
        out = sorted(outfield, key=lambda k: -st["pos"][k, 0])[:4]
    return np.array(out, int)

def score_defensive_line(ctx: MatchContext, stride: int = 5, pc_stride: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    trk, pts, L = ctx.trk, ctx.grid.points, ctx.meta.pitch_length
    frames, per_def = [], []
    idx = np.flatnonzero((trk.poss_team != -1) & ~np.isnan(trk.ball[:, 0]))[::stride]
    for n, i in enumerate(idx):
        st = frame_state(trk, i)
        P, V = st["pos"], st["vel"]
        bl = back_line(st, trk, ctx.role)
        outfield = [k for k in st["dfn"] if ctx.role.get(trk.player_ids[k]) != "GK"]
        gk = [k for k in st["dfn"] if ctx.role.get(trk.player_ids[k]) == "GK"]
        if len(bl) < 3 or not outfield:
            continue
        line_x = float(np.nanmax(P[outfield, 0]))
        med_x, med_vx = float(np.nanmedian(P[bl, 0])), float(np.nanmedian(V[bl, 0]))
        rec = dict(match_id=trk.match_id, frame=int(trk.frames[i]), team_def=int(trk.team_ids[bl[0]]),
                   team_att=int(trk.poss_team[i]), phase=trk.phase[i], line_x=line_x, depth=L / 2 - line_x,
                   spread=float(np.nanstd(P[bl, 0])), stepping_up=med_vx < -0.5, dropping=med_vx > 0.5,
                   gk_gap=float(P[gk[0], 0] - line_x) if gk else np.nan,
                   gk_detected=bool(st["det"][gk[0]]) if gk else False,
                   line_detected=float(st["det"][bl].mean()), ball_x=float(st["ball"][0]))
        if n % (pc_stride // stride) == 0:
            pc = pitch_control(P[st["att"]], V[st["att"]], P[st["dfn"]], V[st["dfn"]], st["ball"], pts)
            behind = pts[:, 0] > line_x
            rec["space_behind"] = float((pc * ctx.value_grid)[behind].sum() * ctx.grid.cell_area)
            # Laggards: back-line defenders deeper than their line by > 1 m. Had they held the line, the strip between
            # the held line and the actual line would be offside territory, so attacking control there is conceded.
            deep = bl[(P[bl, 0] - med_x) > 1.0]
            if len(deep):
                held = max([P[k, 0] for k in outfield if k not in set(deep)] + [med_x])
                strip = (pts[:, 0] > held) & (pts[:, 0] <= line_x)
                rec["conceded_by_line"] = float((pc * ctx.value_grid)[strip].sum() * ctx.grid.cell_area)
                rec["attackers_onside_by_laggard"] = int(((P[st["att"], 0] > held) & (P[st["att"], 0] <= line_x)).sum())
                devs = P[deep, 0] - med_x
                for k, dv in zip(deep, devs):
                    per_def.append(dict(match_id=trk.match_id, frame=rec["frame"], player_id=int(trk.player_ids[k]),
                                        team_id=rec["team_def"], deviation_m=float(dv),
                                        conceded_share=rec["conceded_by_line"] * dv / devs.sum(),
                                        stepping_up=rec["stepping_up"]))
            else:
                rec["conceded_by_line"] = 0.0
        frames.append(rec)
    return pd.DataFrame(frames), pd.DataFrame(per_def)

def step_lag(trk: Tracking, meta: MatchMeta, max_lag: int = 10, min_frames: int = 200) -> pd.DataFrame:
    """Lag (frames) at which each back-line defender's x-velocity best matches the rest of his line."""
    role = dict(zip(meta.players.player_id, meta.players.role))
    rows = []
    for team in (meta.home_id, meta.away_id):
        defending = trk.poss_team == (meta.away_id if team == meta.home_id else meta.home_id)
        cols = [j for j in np.flatnonzero(trk.team_ids == team) if role.get(trk.player_ids[j]) in DEFENDER_ROLES]
        if len(cols) < 3:
            continue
        vx = trk.vel[:, cols, 0] * trk.sign[:, None]   # attacking frame of the team in possession
        for c, j in enumerate(cols):
            others = np.nanmedian(np.delete(vx, c, axis=1), axis=1)
            own = vx[:, c]
            ok = defending & ~np.isnan(own) & ~np.isnan(others)
            if ok.sum() < min_frames:
                continue
            best, best_r = 0, -np.inf
            for lag in range(-max_lag, max_lag + 1):
                o = np.roll(own, -lag)
                m = ok & np.roll(ok, -lag)
                if m.sum() < min_frames:
                    continue
                rr = np.corrcoef(o[m], others[m])[0, 1]
                if rr > best_r:
                    best, best_r = lag, rr
            rows.append(dict(match_id=trk.match_id, player_id=int(trk.player_ids[j]), team_id=int(team),
                             role=role.get(trk.player_ids[j]), lag_s=best / FPS, sync_r=best_r))
    return pd.DataFrame(rows)

def load_match(mid):
    meta = metas[mid]
    trk = parse_tracking(mid, meta)
    add_velocity(trk)
    add_context(trk, meta, phases_all[mid])
    return trk, meta

ROLE_SIDE_MIN_M = 6.0

def match_roles(trk: Tracking, meta: MatchMeta) -> dict:
    """Each player's role for this match: SkillCorner's lineup role, with left and right swapped (LB -> RB, ...)
    when his median position, relative to his team's center and attacking direction, is clearly on the other side."""
    role = dict(zip(meta.players.player_id, meta.players.role))
    idx = np.arange(0, len(trk.frames), 25)
    for j, pid in enumerate(trk.player_ids):
        r = str(role.get(pid, ""))
        if len(r) < 2 or r[0] not in "LR" or not r[1].isupper():
            continue
        team = trk.team_ids[j]
        ys = []
        for i in idx:
            if np.isnan(trk.pos[i, j, 0]):
                continue
            mates = (trk.team_ids == team) & ~np.isnan(trk.pos[i, :, 0])
            s = trk.direction.get((int(team), int(trk.period[i])), 1)
            ys.append((trk.pos[i, j, 1] - np.nanmean(trk.pos[i, mates, 1])) * s)
        if len(ys) < 20:
            continue
        med = float(np.median(ys))
        on_left = med > 0                          # attacking frame: the attacker's left is +y
        if (r[0] == "L" and med < -ROLE_SIDE_MIN_M) or (r[0] == "R" and med > ROLE_SIDE_MIN_M):
            role[pid] = ("R" if on_left is False else "L") + r[1:]
    return role

def process_match(mid: int) -> dict:
    trk, meta = load_match(mid)
    grid = Grid(meta.pitch_length, meta.pitch_width)
    ctx = MatchContext(trk, meta, grid, value_surface(grid.points), ep, match_roles(trk, meta),
                       exclude=mid if CF_LEAVE_ONE_OUT else None,
                       coarse=Grid(105.0, 68.0, res=5.0))   # fixed so maps stack across matches
    ev = events_all[events_all.match_id == mid]
    runs = match_sk_runs(detect_movements(trk, meta, ev), ev)
    scored = pd.DataFrame([score_run(ctx, r) for r in runs.itertuples()], index=runs.index)
    runs = pd.concat([runs, scored], axis=1)
    occ = score_occupation(ctx, ev)
    passes = score_passes(ctx, ev)
    line, line_def = score_defensive_line(ctx)
    lag = step_lag(trk, meta)
    return dict(runs=runs, occupation=occ, passes=passes, line=line, line_def=line_def, lag=lag)

def dtw_matrix(A: np.ndarray, B: np.ndarray, chunk: int = 200) -> np.ndarray:
    """Pairwise DTW between path sets A (n, T, 2) and B (m, T, 2)."""
    n, m, T = len(A), len(B), A.shape[1]
    out = np.empty((n, m))
    for c in range(0, n, chunk):
        a = A[c:c + chunk]
        cost = np.linalg.norm(a[:, None, :, None, :] - B[None, :, None, :, :], axis=-1)   # (c, m, T, T)
        D = np.full((len(a), m, T + 1, T + 1), np.inf)
        D[:, :, 0, 0] = 0
        for i in range(1, T + 1):
            for j in range(1, T + 1):
                D[:, :, i, j] = cost[:, :, i - 1, j - 1] + np.minimum(np.minimum(D[:, :, i - 1, j], D[:, :, i, j - 1]),
                                                                      D[:, :, i - 1, j - 1])
        out[c:c + chunk] = D[:, :, T, T]
    return out

def choose_k(X, ks, precomputed=False, labels_fn=None):
    best = (None, -1, None)
    for k in ks:
        lab = labels_fn(k)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(X, lab, metric="precomputed" if precomputed else "euclidean")
        if s > best[1]:
            best = (k, s, lab)
    return best

def direction_label(dx, dy):
    ang = np.degrees(np.arctan2(dy, dx))
    side = "left" if dy > 0 else "right"
    if abs(ang) <= 30:
        return "forward"
    if abs(ang) >= 150:
        return "backward"
    if abs(ang) < 75:
        return f"forward-diagonal {side}"
    if abs(ang) > 105:
        return f"backward-diagonal {side}"
    return f"lateral {side}"

def classify_run_direction(runs: pd.DataFrame, n_fit: int = 1500, ks=range(4, 11)):
    rng = np.random.default_rng(RANDOM_STATE)
    paths = np.stack(runs.path.values)
    fit = rng.choice(len(runs), min(n_fit, len(runs)), replace=False)
    Dm = dtw_matrix(paths[fit], paths[fit])
    Dm = (Dm + Dm.T) / 2
    np.fill_diagonal(Dm, 0)
    Z = linkage(squareform(Dm, checks=False), "ward")   # "average" chained ~90% of runs into one cluster
    k, sil, lab = choose_k(Dm, ks, precomputed=True, labels_fn=lambda k: fcluster(Z, k, "maxclust"))
    medoids = []
    for c in np.unique(lab):
        members = np.flatnonzero(lab == c)
        medoids.append(fit[members[Dm[np.ix_(members, members)].sum(1).argmin()]])
    assign = dtw_matrix(paths, paths[medoids]).argmin(1)
    names = {}
    for c, mi in enumerate(medoids):
        end = paths[mi][-1]
        names[c] = f"D{c}: {direction_label(*end)} (~{np.linalg.norm(end):.0f} m)"
    sizes = pd.Series([names[a] for a in assign]).value_counts(normalize=True)
    print(f"Run direction: k={k}, silhouette={sil:.2f}; largest cluster holds {sizes.iloc[0]:.1%} of runs")
    return pd.Series([names[a] for a in assign], index=runs.index), medoids

def zone_name(x, y):
    if np.isnan(x):
        return "none"
    third = "defensive third" if x < -17.5 else ("middle third" if x < 17.5 else "final third")
    ay = abs(y)
    lane = "central" if ay < 9.16 else ("half-space" if ay < 20.16 else "wide")
    side = "" if lane == "central" else (" left" if y > 0 else " right")
    return f"{lane}{side}, {third}"

def classify_space_maps(maps: np.ndarray, coarse: Grid, prefix: str, ks=range(4, 11)):
    """PCA + k-means on normalized created-space maps; clusters named by their centroid zone."""
    mass = maps.sum(1, keepdims=True)
    ok = mass[:, 0] > 1e-6
    X = maps[ok] / mass[ok]
    Xp = PCA(n_components=min(10, X.shape[1], len(X) - 1), random_state=RANDOM_STATE).fit_transform(X)
    k, sil, lab = choose_k(Xp, ks, labels_fn=lambda k: KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(Xp))
    names = {}
    for c in np.unique(lab):
        m = X[lab == c].mean(0)
        cx, cy = (m[:, None] * coarse.points).sum(0) / m.sum()
        names[c] = f"{prefix}{c}: {zone_name(cx, cy)}"
    out = np.full(len(maps), f"{prefix}-: no space created", dtype=object)
    out[ok] = [names[l] for l in lab]
    print(f"Space zone ({prefix}): k={k}, silhouette={sil:.2f}")
    return out

def classify_ball_type(runs: pd.DataFrame, events: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    pp = events[(events.event_type == "player_possession") & (events.end_type == "pass")]
    by = {(m, t): g for (m, t), g in pp.groupby(["match_id", "team_id"])}
    out = []
    for r in runs.itertuples():
        g = by.get((r.match_id, r.team_id))
        hit = None
        if g is not None:
            # off-ball run: the ball played by a teammate; carry: the carrier's own pass at the end of the carry
            who = (g.player_id != r.player_id) if r.kind == "off_ball" else (g.player_id == r.player_id)
            c = g[(g.frame_end >= r.frame_start) & (g.frame_end <= r.frame_end + window) & who]
            if len(c):
                hit = c.iloc[0]
        if hit is None:
            out.append(("none", False))
            continue
        ty = hit.player_targeted_y_reception if pd.notna(hit.player_targeted_y_reception) else hit.player_targeted_y_pass
        dy = abs((ty if pd.notna(ty) else hit.y_end) - hit.y_end)
        if hit.furthest_line_break == "last":
            kind = "over the top" if hit.high_pass is True else "through ball on the ground"
        elif dy > 25:
            kind = "switch"
        elif hit.high_pass is True:
            kind = "lofted"
        elif hit.pass_range == "short":
            kind = "short combination"
        elif hit.furthest_line_break in ("first", "second_last"):
            kind = "line-breaking ground pass"
        else:
            kind = "other ground pass"
        out.append((kind, hit.player_targeted_id == r.player_id))
    return pd.DataFrame(out, index=runs.index, columns=["ball_type", "ball_to_runner"])

def run_type_classifier(runs: pd.DataFrame):
    """k-NN on path + start location + role, trained on SkillCorner-labeled runs, applied to the rest."""
    feats = np.c_[np.stack(runs.path.values).reshape(len(runs), -1), runs[["x_start", "y_start"]].values,
                  pd.get_dummies(runs.role_group).values.astype(float)]
    lab = runs.sk_event_subtype
    train = lab.notna().values
    if train.sum() < 30:
        print(f"Only {train.sum()} SkillCorner-labeled runs: k-NN skipped, unmatched runs left unlabelled")
        return lab.fillna("unlabelled"), np.where(train, "skillcorner", "none"), pd.Series(np.nan, index=runs.index), np.nan
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance"))
    acc = cross_val_score(model, feats[train], lab[train].astype(str), cv=5).mean() if train.sum() > 50 else np.nan
    model.fit(feats[train], lab[train].astype(str))
    pred = pd.Series(model.predict(feats), index=runs.index)
    conf = pd.Series(model.predict_proba(feats).max(1), index=runs.index)
    print(f"Run-type k-NN trained on {train.sum()} SkillCorner-labeled runs; 5-fold accuracy: "
          + (f"{acc:.1%}" if pd.notna(acc) else "n/a (too few labels)"))
    final = lab.where(lab.notna(), pred)
    source = np.where(train, "skillcorner", "knn")
    return final, source, conf, acc

COARSE = Grid(105.0, 68.0, res=5.0)

def cosine_rows(A, B):
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)

from matplotlib.lines import Line2D

import textwrap

KIND_STYLE = {"off_ball": dict(color="#d62728", label="off-ball run"),
              "carry": dict(color="#ff7f0e", label="carry (on ball)")}

ATT_C, DEF_C, BEN_C = "#d62728", "#1f77b4", "#2ca02c"

REACTION_S, VMAX, ARRIVAL_SIGMA = 0.7, 7.0, 0.45

GIF_PRE_S, GIF_POST_S = 1.0, 0.5

MIN_VIEW_S = 5.0

PAD_BEFORE_SHARE = 2 / 3

PASS_AFTER_S = 2.0

PASS_SHOW_S = 4.0

PAUSE_START_S, PAUSE_PEAK_S = 0.8, 2.5

PEAK_SEARCH_S = 2.0

TOP_BENEFICIARIES = 1

MIN_BEN_SHARE = 0.15

def arrival_times(xy, vel, points):
    p = xy + vel * REACTION_S
    return REACTION_S + np.linalg.norm(points[None] - p[:, None], axis=-1) / VMAX

TARGET_MIN_CONTROL = 0.5

DEF_CLEAR_M = 3.0

OPEN_SCALE_M = 6.0

TEAM_CLEAR_M = 3.0

CROWD_FACTOR = 0.2

W_SPACE = 1.0

W_VALUE = 1.0

W_FREE = 2.0

W_REACH = 1.0

SUGGEST_CORE_FRAC = 0.25

SUGGEST_FREE_FLOOR = 0.15

POCKET_FRAC = 0.10

POCKET_MIN_SHARE = 0.12

MAX_POCKETS = 3

OFFSIDE_TOL_M = 0.5

BALL_SPEED = 15.0

BALL_LAUNCH_S = 0.3

PASSER_TURN_S_PER_90 = 0.3

TARGET_AREA_FRAC = 0.6

LANE_MARGIN_S = 0.5

LANE_CONTEST_P = 0.35

SPOT_MARGIN_S = 1.5

TURN_S_PER_90 = 0.3

LANE_SKIP_M = 2.0

def offside_mask(st, att):
    """Which of these attackers (indices into st) stand in an offside position: in the opponent's half, ahead of the
    ball and ahead of the second-last defender (attacking toward +x)."""
    P, ball = st["pos"], st["ball"]
    dx = np.sort(P[st["dfn"], 0])[::-1]
    line = dx[1] if len(dx) > 1 else -np.inf
    x = P[att, 0]
    return (x > 0) & (x > ball[0] + OFFSIDE_TOL_M) & (x > line + OFFSIDE_TOL_M)

def possession_check(st):
    """False when the closest player to the ball (within CARRIER_R_M) is a defender: the possession tag may be off."""
    P, ball = st["pos"], st["ball"]
    if np.isnan(ball).any():
        return True
    da = np.linalg.norm(P[st["att"]] - ball, axis=1).min() if len(st["att"]) else np.inf
    dd = np.linalg.norm(P[st["dfn"]] - ball, axis=1).min() if len(st["dfn"]) else np.inf
    return not (dd <= CARRIER_R_M and dd < da)

ROOM_PC = 0.5

ROOM_FRAC = 0.08

ROOM_R_MAX_M = 12.0

ROOM_REACH_M = 3.0

ROOM_MIN_M2 = 40.0

ROOM_KEEP_S = 2.0

ROOM_TARGET = 0.5

ROOM_DROP = 0.10

ROOM_KEEP_X = [0.0, 4.0, 15.0, 25.0, 45.0, 70.0, 125.0, 200.0]

ROOM_KEEP_Y = [0.37, 0.60, 0.67, 0.70, 0.71, 0.76, 0.81, 0.90]

W_ROOM = 1.0

POCKET_SWITCH = 0.10

def keep_chance(room):
    """Chance the team still has the ball shortly after a pass into a spot with this much free room (m²)."""
    return float(np.interp(room, ROOM_KEEP_X, ROOM_KEEP_Y))

def free_room(grid, pc, spot, d_def, opened=None, need_control=True, margin=None):
    """Area (m²) of the connected free patch around `spot`: inside the opened space (opened >= ROOM_FRAC of its peak;
    skipped when `opened` is None), attackers control it (pc >= ROOM_PC) and no defender is within DEF_CLEAR_M (`d_def`,
    each grid point's distance to the nearest defender), within ROOM_R_MAX_M. `pc` covers every grid point (0 where
    not computed). The spot itself may sit just off such a patch (he takes the ball into it): the largest patch
    touching ROOM_REACH_M around the spot counts. 0 when there is none.
    margin (per grid point, seconds: the quickest defender's arrival minus this receiver's): the room is then his own,
    not his team's (review set 12: two runners into the same spot showed the same room). Each cell of the free patch
    counts by his chance of getting there before any defender (1 / (1 + exp(-margin / ARRIVAL_SIGMA)): a half for a
    dead heat, nearly all of it with a clear lead, little when defenders are clearly closer), so a runner who is too
    far away has very little room, never exactly the same as another's."""
    from scipy.ndimage import label
    spot = np.asarray(spot, float)
    near = np.linalg.norm(grid.points - spot, axis=1) <= ROOM_R_MAX_M
    mask = near & (d_def >= DEF_CLEAR_M)
    if margin is not None:
        margin = np.asarray(margin, float)
    if need_control:                       # without it: free of defenders right now, whoever gets there first
        mask &= np.nan_to_num(pc, nan=0.0) >= ROOM_PC
    if opened is not None:
        mask &= opened >= ROOM_FRAC * max(float(opened.max()), 1e-12)
    lab, n = label(mask.reshape(grid.ny, grid.nx))
    lab = lab.ravel()
    touch = np.unique(lab[(np.linalg.norm(grid.points - spot, axis=1) <= ROOM_REACH_M) & (lab > 0)])
    if not len(touch):
        return 0.0
    if margin is not None:
        w = 1 / (1 + np.exp(-margin / ARRIVAL_SIGMA))
        return float(max(w[lab == k].sum() for k in touch) * grid.cell_area)
    return float(max((lab == k).sum() for k in touch) * grid.cell_area)

def receiver_margin(P, V, col, dfn, points):
    """Per point: the quickest defender's arrival time minus this receiver's (seconds; positive = he gets there first).
    The `margin` free_room takes for one receiver's own room."""
    t_his = arrival_times(P[[col]], V[[col]], points)[0]
    t_def = arrival_times(P[dfn], V[dfn], points).min(0) if len(dfn) else np.full(len(points), 99.0)
    return t_def - t_his

def room_at(grid, P, V, att, dfn, ball, spot, opened=None):
    """free_room with pitch control computed only near the spot (for scripts and checks outside a scene)."""
    spot = np.asarray(spot, float)
    near = np.linalg.norm(grid.points - spot, axis=1) <= ROOM_R_MAX_M + grid.res
    pc = np.zeros(len(grid.points))
    pc[near] = pitch_control(P[att], V[att], P[dfn], V[dfn], ball, grid.points[near])
    d_def = np.linalg.norm(grid.points[:, None] - P[dfn][None], axis=-1).min(1)
    return free_room(grid, pc, spot, d_def, opened)

def opened_pockets(ctx, opened):
    """Separate pockets of opened space: connected areas above POCKET_FRAC of the peak, each holding at least
    POCKET_MIN_SHARE of the opened space (largest first, at most MAX_POCKETS). Returns a list of boolean cell masks."""
    from scipy.ndimage import label
    g = ctx.grid
    if opened.max() <= 0:
        return []
    lab, n = label((opened >= POCKET_FRAC * opened.max()).reshape(g.ny, g.nx))
    lab = lab.ravel()
    tot = opened.sum()
    masks = [lab == k for k in range(1, n + 1)]
    masks = [m for m in masks if opened[m].sum() >= POCKET_MIN_SHARE * tot]
    return sorted(masks, key=lambda m: -opened[m].sum())[:MAX_POCKETS]

PASS_LONG_M = 25.0

PASS_LONG_SPAN_M = 30.0

LONG_PASS_RISK = 0.4

PITCH_LEN, PITCH_HALF_LEN = 105.0, 52.5

PASS_MODEL = None

PASS_FEATURES = ["pass_m", "lane_margin", "spot_margin", "lane_defenders", "passer_turn_deg", "turn_deg",
                 "near_def_spot", "near_def_ball", "forward", "lateral", "spot_x", "line_dist", "def_near_spot",
                 "def_near_line", "recv_speed",
                 # 2026-12-09, so the models tell runners apart (two runners into one spot showed the same numbers):
                 "recv_dist", "t_run", "recv_closing", "timing", "def_closing_ball", "spot_wide", "xt_gain"]

CHOICE_EXTRA = ["reach", "reach_gap", "xt_gap"]

PASS_MODEL_FEATURES = None

CHOICE_FEATURES = None

PASSER_PRESSURE_M = 10.0

PASS_OPEN_P = 0.70

W_PASS = 1.0

PASS_CANDIDATES = 10

PASS_AWARE_TOP = 4

LEAD_MIN_CLEAR_M = 10.0

LEAD_MARGIN_S = 1.0

LEAD_MAX_M = 15.0

LEAD_STEP_M = 1.0

LEAD_MIN_P = 0.5

CHOICE_MODEL = None

PLAYED_MIN_P = 0.20

CHOICE_MIN_AUC = 0.60

def pass_played(feats: dict) -> float:
    """Chance a player would choose a pass with these features among his options (NaN without the model)."""
    if CHOICE_MODEL is None:
        return float("nan")
    X = pd.DataFrame([{k: feats.get(k, np.nan) for k in (CHOICE_FEATURES or PASS_FEATURES)}])
    return float(np.clip(CHOICE_MODEL.predict(X)[0], 0.0, 1.0))

def pass_success(feats: dict) -> float:
    """Chance a pass with these features succeeds: the fitted PASS_MODEL, or a stand-in from the lane and spot."""
    if PASS_MODEL is not None:
        X = pd.DataFrame([{k: feats.get(k, np.nan) for k in (PASS_MODEL_FEATURES or PASS_FEATURES)}])
        return float(np.clip(PASS_MODEL.predict(X)[0], 0.01, 0.99))
    return float(np.clip((1 - feats["_p_lane"]) * (1 - feats["_p_spot"]), 0.01, 0.99))

def pass_long_risk(dist):
    """Extra chance a pass of `dist` metres goes astray just from its length: 0 up to PASS_LONG_M, rising to
    LONG_PASS_RISK at PASS_LONG_M + PASS_LONG_SPAN_M."""
    return LONG_PASS_RISK * np.clip((np.asarray(dist, float) - PASS_LONG_M) / PASS_LONG_SPAN_M, 0, 1)

PASSER_TURN_CONTEST_DEG = 120.0

def pass_reach_raw(feats: dict) -> float:
    """The pass-success trees' own output, before calibration (the scale the played model's comparison with the other
    options was fitted on); NaN without the model."""
    if PASS_MODEL is None or not hasattr(PASS_MODEL, "model"):
        return float("nan")
    X = pd.DataFrame([{k: feats.get(k, np.nan) for k in (PASS_MODEL_FEATURES or PASS_FEATURES)}])
    return float(np.clip(PASS_MODEL.model.predict(X)[0], 0.01, 0.99))

def value_at(ctx):
    """xThreat at any point (the value of the nearest grid cell), for pass_risk's xt_gain."""
    pts = ctx.grid.points
    return lambda xy: float(ctx.value_grid[np.argmin(((pts - np.asarray(xy, float)) ** 2).sum(1))])

def pass_options(P, V, dfn, ball, cols, passer_col=None, value_fn=None):
    """The passer's options at this moment, as SkillCorner lists them: a pass to where each teammate is now. Each with
    the success trees' raw output and the xThreat gain, for the played model's comparison (pass_risk `others`)."""
    ks = [int(k) for k in cols if k != passer_col and not np.isnan(P[k]).any()]
    fs = [pass_risk(P, V, dfn, ball, k, P[k], passer_col, value_fn=value_fn, features_only=True) for k in ks]
    if not ks:
        return []
    if PASS_MODEL is not None and hasattr(PASS_MODEL, "model"):     # one call for all of them (it's per frame)
        X = pd.DataFrame([{n: f.get(n, np.nan) for n in (PASS_MODEL_FEATURES or PASS_FEATURES)} for f in fs])
        reach = np.clip(PASS_MODEL.model.predict(X), 0.01, 0.99)
    else:
        reach = np.full(len(ks), np.nan)
    return [dict(col=k, reach=float(r), xt=f.get("xt_gain", np.nan)) for k, r, f in zip(ks, reach, fs)]

def pass_risk(P, V, dfn, ball, r_col, spot, passer_col=None, value_fn=None, others=None, features_only=False):
    """How hard is it to get the ball to `spot` for teammate r_col right now? The whole pass, not just the race:
      lane   the pass's path: the best margin any defender has to reach a point on it before the ball
             (seconds; positive = the ball gets there first), shown as the chance he cuts it out;
      spot   the receiver can take the ball once both he and the ball are there (his time includes turning if he is
             running the other way); margin over the quickest defender to the spot, shown as the chance he's beaten.
    Contested when a defender reaches the ball's path more than LANE_MARGIN_S before it, or the spot more than
    SPOT_MARGIN_S before the receiver can take the ball there. Returns the numbers shown when the star is clicked.
    value_fn: xThreat at a point (value_at), for xt_gain. others: the passer's other options now (pass_options), so
    the played model can compare this one with them (NaN without either). features_only: just the features (no
    models), for pass_options."""
    spot = np.asarray(spot, float)
    dist = float(np.linalg.norm(spot - ball))
    # the passer has to face the pass first: extra time if he is running away from it
    p_ang = 0.0
    if passer_col is not None:
        pv, to_spot = V[passer_col], spot - ball
        sp_p = float(np.linalg.norm(pv))
        if sp_p > 2:
            p_ang = float(np.degrees(np.arccos(np.clip(pv @ to_spot / (sp_p * np.linalg.norm(to_spot) + 1e-9), -1, 1))))
    launch = BALL_LAUNCH_S + PASSER_TURN_S_PER_90 * max(p_ang - 45, 0) / 90
    t_ball = launch + dist / BALL_SPEED
    v = V[r_col]
    to = spot - P[r_col]
    speed = float(np.linalg.norm(v))
    ang = float(np.degrees(np.arccos(np.clip(v @ to / (speed * np.linalg.norm(to) + 1e-9), -1, 1)))) if speed > 1 else 0.0
    turn = TURN_S_PER_90 * ang / 90 if speed > 2 else 0.0
    t_run = float(arrival_times(P[[r_col]], V[[r_col]], spot[None])[0, 0]) + turn
    t_recv = max(t_run, t_ball)
    t_def = float(arrival_times(P[dfn], V[dfn], spot[None])[:, 0].min()) if len(dfn) else 99.0
    spot_margin = t_def - t_recv
    n = max(int(dist // 2), 1)
    path = ball[None] + (spot - ball)[None] * np.linspace(0, 1, n + 1)[1:-1, None] if n > 1 else np.zeros((0, 2))
    path = path[np.linalg.norm(path - ball, axis=1) >= LANE_SKIP_M] if len(path) else path
    sig = lambda m: 1 / (1 + np.exp(np.asarray(m) / ARRIVAL_SIGMA))      # chance a defender wins, from a margin
    if len(path) and len(dfn):
        t_b = launch + np.linalg.norm(path - ball, axis=1) / BALL_SPEED
        each = (arrival_times(P[dfn], V[dfn], path) - t_b[None]).min(1)     # each defender's best margin on the path
        lane_margin = float(each.min())
        p_each = sig(each + LANE_MARGIN_S)
        p_lane = float(1 - np.prod(1 - p_each))                             # any of them cuts it out
        p_lane = float(1 - (1 - p_lane) * (1 - pass_long_risk(dist)))        # ...or the long ball goes astray
        in_lane = int((p_each > 0.2).sum())
    else:
        lane_margin, p_lane, in_lane = 99.0, float(pass_long_risk(dist)), 0
    p_spot = float(sig(spot_margin + SPOT_MARGIN_S))
    recv_dist = float(np.linalg.norm(to))
    recv_closing = float(v @ to / (recv_dist + 1e-9)) if recv_dist > 0.5 else 0.0   # his speed toward the spot
    def_closing = 0.0                              # pressure on the passer: the fastest defender closing on the ball
    if len(dfn):
        to_b = ball[None] - P[dfn]
        d_b = np.linalg.norm(to_b, axis=1)
        close = (d_b < PASSER_PRESSURE_M) & (d_b > 0.1)
        if close.any():
            def_closing = float(max(0.0, ((V[dfn][close] * to_b[close]).sum(1) / d_b[close]).max()))
    xt_gain = float(value_fn(spot) - value_fn(ball)) if value_fn is not None else float("nan")
    near_spot = float(np.linalg.norm(P[dfn] - spot, axis=1).min()) if len(dfn) else 30.0
    near_ball = float(np.linalg.norm(P[dfn] - ball, axis=1).min()) if len(dfn) else 30.0
    if len(dfn):                                   # how close defenders stand to the straight line of the pass
        seg = spot - ball
        tt = np.clip(((P[dfn] - ball) @ seg) / (seg @ seg + 1e-9), 0, 1)
        dline = np.linalg.norm(P[dfn] - (ball + tt[:, None] * seg), axis=1)
        line_dist = float(dline.min())
        def_near_line = int((dline < 3.0).sum())
        def_near_spot = int((np.linalg.norm(P[dfn] - spot, axis=1) < 5.0).sum())
    else:
        line_dist, def_near_line, def_near_spot = 30.0, 0, 0
    feats = dict(pass_m=dist, lane_margin=float(np.clip(lane_margin, -5, 5)),
                 spot_margin=float(np.clip(spot_margin, -5, 5)), lane_defenders=in_lane, passer_turn_deg=p_ang,
                 turn_deg=ang, near_def_spot=min(near_spot, 30.0), near_def_ball=min(near_ball, 30.0),
                 forward=float(spot[0] - ball[0]), lateral=float(abs(spot[1] - ball[1])), spot_x=float(spot[0]),
                 line_dist=min(line_dist, 30.0), def_near_spot=def_near_spot, def_near_line=def_near_line,
                 recv_speed=float(np.linalg.norm(V[r_col])), recv_dist=recv_dist, t_run=float(min(t_run, 15.0)),
                 recv_closing=recv_closing, timing=float(np.clip(t_ball - t_run, -10, 10)),
                 def_closing_ball=def_closing, spot_wide=float(abs(spot[1])), xt_gain=xt_gain,
                 _p_lane=p_lane, _p_spot=p_spot)
    if features_only:
        return feats
    p_ok = pass_success(feats)
    reach = pass_reach_raw(feats)
    rest = [o for o in (others or []) if o["col"] != r_col]
    feats.update(reach=reach,
                 reach_gap=reach - max(o["reach"] for o in rest) if rest else float("nan"),
                 xt_gap=xt_gain - np.nanmax([o["xt"] for o in rest]) if rest and np.isfinite([o["xt"] for o in rest]).any()
                 else float("nan"))
    if PASS_MODEL is not None:
        contested = bool(p_ok < PASS_OPEN_P)
    else:
        contested = bool(p_lane > LANE_CONTEST_P or spot_margin < -SPOT_MARGIN_S)
    against_run = bool(p_ang >= PASSER_TURN_CONTEST_DEG)       # p_ang is 0 unless the passer is running (> 2 m/s)
    p_played = pass_played(feats)
    rare = bool(p_played == p_played and p_played < PLAYED_MIN_P   # players rarely try a pass like this
                and CHOICE_AUC == CHOICE_AUC and CHOICE_AUC >= CHOICE_MIN_AUC)
    contested = contested or against_run or rare
    return dict(lane=round(p_lane, 3), spot=round(p_spot, 3), lane_defenders=in_lane, passer_turn_deg=round(p_ang),
                lane_margin=round(lane_margin, 2), spot_margin=round(spot_margin, 2), pass_m=round(dist, 1),
                t_ball=round(t_ball, 2), t_run=round(t_run, 2), t_def=round(t_def, 2), turn_deg=round(ang),
                lane_cut=bool(p_lane > LANE_CONTEST_P), spot_beaten=bool(spot_margin < -SPOT_MARGIN_S),
                p_success=round(p_ok, 3), model=PASS_MODEL is not None, against_run=against_run,
                p_played=None if p_played != p_played else round(p_played, 3), rare=rare,
                features={k: round(float(feats[k]), 3) for k in PASS_FEATURES + CHOICE_EXTRA}, contested=contested)

def find_beneficiary(ctx, run, i, created, exclude_pids=(), core_frac=None, free_floor=0.0, pockets=False,
                     offside=False, exclude_carrier=False, center_target=False) -> dict | None:
    """Teammates who can use the opened space. Each spot counts by
    (space created there) × value × how free it is now (attacking control above 0.5, no defender within 3 m)
    × his chance of getting there first × (reduced if another teammate is already there).
    Returns the main beneficiary plus a ranking with each teammate's best target spot.
    Dashboard options (scoring uses the defaults): core_frac keeps targets inside the opened space; free_floor lets
    contested space still count; pockets finds each separate pocket of opened space and its best runner; offside and
    exclude_carrier leave out players in an offside position and the player on the ball."""
    trk, pts = ctx.trk, ctx.grid.points
    st = frame_state(trk, i, run.team_id)
    excl = set(int(p) for p in exclude_pids) | {int(run.player_id)}
    if exclude_carrier:
        car = ball_carrier(st, trk)
        if car is not None:
            excl.add(car)
    att = np.array([k for k in st["att"] if int(trk.player_ids[k]) not in excl
                    and ROLE_GROUP.get(ctx.role.get(trk.player_ids[k]), "OTHER") not in BEN_EXCLUDE_GROUPS
                    and ctx.role.get(trk.player_ids[k]) != "GK"])
    if offside and len(att):
        att = att[~offside_mask(st, att)]
    if len(att) == 0:
        return None
    P, V, ball = st["pos"], st["vel"], st["ball"]
    mover = [k for k in st["att"] if trk.player_ids[k] == run.player_id]
    mates = np.array([k for k in st["att"] if k not in mover])
    pc = pitch_control(P[mates], V[mates], P[st["dfn"]], V[st["dfn"]], ball, pts)
    control_free = np.clip((pc - TARGET_MIN_CONTROL) / (1 - TARGET_MIN_CONTROL), 0, 1)
    d_def = np.linalg.norm(pts[None] - P[st["dfn"]][:, None], axis=-1).min(0)
    openness = np.clip((d_def - DEF_CLEAR_M) / (OPEN_SCALE_M - DEF_CLEAR_M), 0, 1)   # 0 within 3 m, 1 from 6 m
    free = control_free * openness
    opened = np.clip(created, 0, None) * ctx.value_grid
    pocket_masks = opened_pockets(ctx, opened) if pockets else []
    if pocket_masks:                       # inside the opened space: the core of each pocket
        in_core = np.zeros(len(pts), bool)
        for m in pocket_masks:
            in_core |= m & (opened >= (core_frac or 0) * opened[m].max())
    elif core_frac and opened.max() > 0:
        in_core = opened >= core_frac * opened.max()
    else:
        in_core = np.ones(len(pts), bool)
    free_used = free_floor + (1 - free_floor) * free          # free_floor > 0: contested space still counts a little
    gain = (np.clip(created, 0, None) ** W_SPACE) * (ctx.value_grid ** W_VALUE) * (free_used ** W_FREE) * in_core
    if gain.sum() <= 0:
        return None                                                   # space opened, but none of it is usable now
    t_att = arrival_times(P[att], V[att], pts)
    t_def = arrival_times(P[st["dfn"]], V[st["dfn"]], pts).min(0)
    if CB_FINAL_THIRD_ONLY:                # center-backs: anywhere but the final third
        is_cb = np.array([ROLE_GROUP.get(ctx.role.get(trk.player_ids[k]), "OTHER") == "CB" for k in att])
        final_third = pts[:, 0] >= PITCH_HALF_LEN - PITCH_LEN / 3
        cb_block = is_cb[:, None] & final_third[None]
    else:
        cb_block = np.zeros((len(att), len(pts)), bool)
    # long passes are harder: a spot far from the ball counts for less (see pass_long_risk)
    long_pen = 1 - pass_long_risk(np.linalg.norm(pts - ball, axis=1))
    ease = 1 / (1 + np.exp(-(t_def - t_att) / ARRIVAL_SIGMA))          # (teammates, cells)
    near = np.linalg.norm(pts[None] - P[att][:, None], axis=-1) < TEAM_CLEAR_M   # (teammates, cells)
    others_there = near.sum(0)[None] - near                            # other teammates already at each spot
    crowd = np.where(others_there > 0, CROWD_FACTOR, 1.0)
    score = (ease ** W_REACH) * gain[None] * crowd * long_pen[None] * ~cb_block
    benefit = score.sum(1) * ctx.grid.cell_area
    if benefit.max() <= 0:
        return None
    # Contested: how likely a pass played into the spot now is to work (pass_risk): cut out on the way, beaten to the
    # spot, or the receiver turning. "Gets there first" (ease) stays the runner's own race to the spot.
    risk = {}
    car = ball_carrier(st, trk)
    passer = next((k for k in st["att"] if int(trk.player_ids[k]) == car), None) if car is not None else None

    vfn = value_at(ctx)
    options = pass_options(P, V, st["dfn"], ball, st["att"], passer, vfn)   # what else the passer could play now

    def prisk(r, c):                        # see pass_risk: lane, spot race, turns, and the chance it works
        if (r, c) not in risk:
            risk[(r, c)] = pass_risk(P, V, st["dfn"], ball, int(att[r]), pts[c], passer, vfn, options)
        return risk[(r, c)]

    def is_contested(r, c):
        return prisk(r, c)["contested"]

    pass_aware = set(np.argsort(-benefit)[:PASS_AWARE_TOP].tolist()) if W_PASS > 0 else set()
    room_cache = {}

    def room_c(r, c):                       # teammate r's own free room next to cell c (see free_room), cached
        if (r, c) not in room_cache:
            room_cache[(r, c)] = free_room(ctx.grid, pc, pts[c], d_def, opened, margin=t_def - t_att[r])
        return room_cache[(r, c)]

    def free_now_c(c):                      # free of defenders right now, whoever gets there first (for the wording:
        return free_room(ctx.grid, pc, pts[c], d_def, opened, need_control=False)   # a long run vs no room)

    def quality(r, c):                      # chance the pass works x chance the team keeps it there
        return prisk(r, c)["p_success"] ** W_PASS * keep_chance(room_c(r, c)) ** W_ROOM

    def pick(r, row, mask=None):            # a teammate's spot: the best cell, or the middle of his best area, then
        row = row if mask is None else row * mask   # the easiest pass among the best cells there (passer's view)
        c = int(np.argmax(row))
        if row[c] <= 0:
            return c
        top = row >= TARGET_AREA_FRAC * row[c]
        if center_target:
            w = row[top]
            cen = (pts[top] * w[:, None]).sum(0) / w.sum()
            cand = np.flatnonzero(top)
            c = int(cand[np.argmin(np.linalg.norm(pts[cand] - cen, axis=1))])
        if r in pass_aware:
            cand = np.flatnonzero(top)
            cand = cand[np.argsort(-row[cand])][:PASS_CANDIDATES]
            cand = np.unique(np.append(cand, c))
            val = [row[k] * quality(r, int(k)) for k in cand]
            c = int(cand[int(np.argmax(val))])
        return c

    best_c = np.array([pick(r, score[r]) for r in range(len(att))])    # each teammate's best spot
    rows = np.arange(len(att))
    pass_p = np.array([prisk(r, c)["p_success"] if r in pass_aware else 1.0 for r, c in zip(rows, best_c)])
    rooms = np.array([room_c(r, int(c)) for r, c in zip(range(len(att)), best_c)])
    keep = np.array([keep_chance(rm) for rm in rooms])
    ranking = pd.DataFrame({"player_id": trk.player_ids[att], "col": att, "benefit": benefit,
                            "share": benefit / max(benefit.sum(), 1e-12),
                            "tx": pts[best_c, 0], "ty": pts[best_c, 1], "time_s": t_att[rows, best_c],
                            "ease": ease[rows, best_c],
                            "dist_m": np.linalg.norm(pts[best_c] - P[att], axis=1),
                            "control_at_spot": pc[best_c], "nearest_def_m": d_def[best_c],
                            "free_at_spot": free[best_c],
                            "contested": [is_contested(r, c) for r, c in zip(rows, best_c)],
                            "pass_p": pass_p, "keep": keep, "room_m2": rooms,
                            "rank": benefit * pass_p ** W_PASS * keep ** W_ROOM, "lead_m": 0.0}
                           ).sort_values("rank", ascending=False)
    ranking["name"] = ranking.player_id.map(mins["name"])
    pos_of = {int(a_): r for r, a_ in enumerate(att)}
    ranking["risk"] = [risk.get((pos_of[int(col)], int(c)), {}) for col, c in
                       zip(ranking.col, best_c[[pos_of[int(col)] for col in ranking.col]])]
    # room at each spot: too little free area around it and the suggestion is contested ("tight space")
    ranking["tight"] = ranking.room_m2 < ROOM_MIN_M2
    ranking["contested"] = ranking.contested.astype(bool) | ranking.tight
    cell_of_row = {int(col): int(best_c[pos_of[int(col)]]) for col in ranking.col}
    ranking["risk"] = [dict(rk, room_m2=round(float(rm), 1), tight=bool(t), keep=round(float(kp), 3),
                            room_min=round(ROOM_MIN_M2, 0), free_now_m2=round(free_now_c(cell_of_row[int(col)]), 0))
                       for rk, rm, t, kp, col in zip(ranking.risk, ranking.room_m2, ranking.tight, ranking.keep,
                                                     ranking.col)]
    # Compare the separate pockets of opened space (review set 8 and Ben's notes: a roomier space behind can be the
    # better option). Each pocket's worth = its threat-weighted space x the quality of the best pass into it; the
    # best pocket gets the main suggestion. The sum over pockets is the movement's usable space at this moment.
    pocket_quality = []
    cell_area = ctx.grid.cell_area
    for m in pocket_masks:
        sub = score * m[None]
        cands = [r for r in np.argsort(-sub.max(1))[:3] if sub[r].max() > 0]
        best = None
        for r in cands:
            c = pick(r, score[r], m)
            q = quality(r, c)
            if best is None or q > best[2]:
                best = (r, c, q)
        if best is None:
            continue
        r, c, q = best
        value = float(opened[m].sum() * cell_area)
        pocket_quality.append(dict(col=int(att[r]), player_id=int(trk.player_ids[att[r]]), cell=int(c),
                                   p=round(float(prisk(r, c)["p_success"]), 3), room_m2=round(room_c(r, c), 1),
                                   keep=round(keep_chance(room_c(r, c)), 3), tight=bool(room_c(r, c) < ROOM_MIN_M2),
                                   free_now_m2=round(free_now_c(c), 0), rare=bool(prisk(r, c).get("rare")),
                                   played=prisk(r, c).get("p_played"),
                                   value=value, worth=value * q))
    if pocket_quality:
        top_cell = int(ctx.grid.cell(np.array([ranking.iloc[0].tx, ranking.iloc[0].ty]))[0])
        main = next((k for k, m in enumerate(pocket_masks) if m[top_cell]), None)
        k_best = int(np.argmax([pq["worth"] for pq in pocket_quality]))
        main_q = next((pq for pq in pocket_quality if main is not None and pocket_masks[main][pq["cell"]]), None)
        best_q = pocket_quality[k_best]
        if main_q is None or best_q["worth"] > (1 + POCKET_SWITCH) * main_q["worth"]:
            r, c = pos_of[best_q["col"]], best_q["cell"]
            i0 = ranking.index[ranking.col == best_q["col"]][0]
            rk = dict(prisk(r, c), room_m2=best_q["room_m2"], tight=best_q["tight"], keep=best_q["keep"],
                      room_min=round(ROOM_MIN_M2, 0), free_now_m2=best_q["free_now_m2"], switched=True)
            ranking.loc[i0, ["tx", "ty", "time_s", "ease", "pass_p", "keep", "room_m2"]] = [
                float(pts[c, 0]), float(pts[c, 1]), float(t_att[r, c]), float(ease[r, c]), best_q["p"],
                best_q["keep"], best_q["room_m2"]]
            ranking.loc[i0, "dist_m"] = float(np.linalg.norm(pts[c] - P[att[r]]))
            ranking.loc[i0, ["tight", "contested"]] = [best_q["tight"], bool(rk["contested"] or best_q["tight"])]
            ranking.at[i0, "risk"] = rk
            ranking.loc[i0, "rank"] = float(ranking["rank"].max()) * 1.001 + 1e-12
            ranking = ranking.sort_values("rank", ascending=False)
            best_c[r] = c
        usable_value = float(sum(pq["worth"] for pq in pocket_quality))
    else:
        t0 = ranking.iloc[0]
        usable_value = float(opened.sum() * cell_area * t0.pass_p ** W_PASS * t0.keep ** W_ROOM)
    # lead pass: if the top runner has a long free run toward goal from his spot, play it ahead for him to run onto
    r0 = pos_of[int(ranking.iloc[0].col)]
    c0 = int(best_c[r0])
    start = pts[c0].astype(float)
    u = np.array([PITCH_HALF_LEN, 0.0]) - start
    u = u / (np.linalg.norm(u) + 1e-9)
    clear = 0.0
    for d in np.arange(LEAD_STEP_M, LEAD_MAX_M + LEAD_MIN_CLEAR_M + 1e-6, LEAD_STEP_M):
        s_ = start + u * d
        if s_[0] > PITCH_HALF_LEN - 2 or abs(s_[1]) > 32:
            break
        t_r = float(arrival_times(P[[att[r0]]], V[[att[r0]]], s_[None])[0, 0])
        t_d = float(arrival_times(P[st["dfn"]], V[st["dfn"]], s_[None])[:, 0].min()) if len(st["dfn"]) else 99.0
        if t_d - t_r < LEAD_MARGIN_S:
            break
        clear = float(d)
    if clear >= LEAD_MIN_CLEAR_M:
        d_lead = min(clear - LEAD_STEP_M, LEAD_MAX_M)
        s_ = start + u * d_lead
        rk = pass_risk(P, V, st["dfn"], ball, int(att[r0]), s_, passer, vfn, options)
        if rk["p_success"] >= LEAD_MIN_P:
            rk = dict(rk, lead=True, lead_m=round(d_lead, 1), clear_m=round(clear, 1), tight=False,
                      room_m2=round(free_room(ctx.grid, pc, s_, d_def, margin=t_def - t_att[r0]), 1),
                      from_x=round(float(start[0]), 1), from_y=round(float(start[1]), 1))
            i0 = ranking.index[0]
            ranking.loc[i0, ["tx", "ty", "lead_m"]] = [float(s_[0]), float(s_[1]), float(d_lead)]
            ranking.loc[i0, "time_s"] = float(arrival_times(P[[att[r0]]], V[[att[r0]]], s_[None])[0, 0])
            ranking.loc[i0, "dist_m"] = float(np.linalg.norm(s_ - P[att[r0]]))
            ranking.loc[i0, "contested"] = bool(rk["contested"])    # a long free run is never tight
            ranking.loc[i0, ["tight", "room_m2"]] = [False, float(rk["room_m2"])]
            ranking.at[i0, "risk"] = rk
    top = ranking.iloc[0]
    found_pockets = []
    if len(pocket_masks) > 1:              # the best runner into each pocket (a different player for each)
        used = set()
        tot = opened.sum()
        for m in pocket_masks:
            sub = score * m[None]
            order = np.argsort(-sub.max(1))
            r = next((r for r in order if sub[r].max() > 0 and int(trk.player_ids[att[r]]) not in used), None)
            if r is None:
                continue
            c = pick(r, score[r], m)
            pid = int(trk.player_ids[att[r]])
            used.add(pid)
            room = room_c(r, c)
            found_pockets.append(dict(player_id=pid, name=mins["name"].get(pid, str(pid)), col=int(att[r]),
                                      tx=float(pts[c, 0]), ty=float(pts[c, 1]), time_s=float(t_att[r, c]),
                                      ease=float(ease[r, c]),
                                      contested=is_contested(r, c) or room < ROOM_MIN_M2,
                                      risk=dict(risk[(r, c)], room_m2=round(room, 1), tight=room < ROOM_MIN_M2,
                                                keep=round(keep_chance(room), 3), free_now_m2=round(free_now_c(c), 0),
                                                room_min=round(ROOM_MIN_M2, 0)),
                                      score=float(sub[r, c]), pocket_share=float(opened[m].sum() / tot),
                                      cx=float((opened[m] * pts[m, 0]).sum() / opened[m].sum()),
                                      cy=float((opened[m] * pts[m, 1]).sum() / opened[m].sum())))
    return dict(col=int(top.col), player_id=int(top.player_id), name=top["name"], target=np.array([top.tx, top.ty]),
                benefit=float(top.benefit), share=float(top.share), time_s=float(top.time_s), ease=float(top.ease),
                dist_m=float(top.dist_m), control=float(top.control_at_spot), nearest_def_m=float(top.nearest_def_m),
                ranking=ranking, frame_idx=int(i),
                usable=score.max(0), owner=trk.player_ids[att][np.argmax(score, axis=0)], contested=bool(top.contested),
                pockets=found_pockets, lead_m=float(top.lead_m), room_m2=float(top.room_m2), tight=bool(top.tight),
                pocket_quality=pocket_quality, usable_value=usable_value,
                space_value=float(opened.sum() * ctx.grid.cell_area))

def draw_pitch(ax, L=105, W=68, color="#999"):
    ax.plot([-L / 2, L / 2, L / 2, -L / 2, -L / 2], [-W / 2, -W / 2, W / 2, W / 2, -W / 2], color=color, lw=1)
    ax.plot([0, 0], [-W / 2, W / 2], color=color, lw=1)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, color=color, lw=1))
    for s in (-1, 1):
        ax.plot([s * L / 2, s * (L / 2 - 16.5), s * (L / 2 - 16.5), s * L / 2], [-20.16, -20.16, 20.16, 20.16], color=color, lw=1)
        ax.plot([s * L / 2, s * (L / 2 - 5.5), s * (L / 2 - 5.5), s * L / 2], [-9.16, -9.16, 9.16, 9.16], color=color, lw=1)
    ax.set_xlim(-L / 2 - 2, L / 2 + 2); ax.set_ylim(-W / 2 - 2, W / 2 + 2); ax.set_aspect("equal"); ax.axis("off")

def match_clock(trk, i):
    p = trk.period[i]
    start = trk.frames[trk.period == p].min()
    secs = (trk.frames[i] - start) / FPS + (45 * 60 if p == 2 else 0)
    return f"{int(secs // 60):02d}:{int(secs % 60):02d}"

def build_ctx(mid):
    trk, meta = load_match(mid)
    grid = Grid(meta.pitch_length, meta.pitch_width)
    return MatchContext(trk, meta, grid, value_surface(grid.points), ep, match_roles(trk, meta),
                        exclude=mid if CF_LEAVE_ONE_OUT else None, coarse=COARSE)

def run_scene(ctx, run, i, with_created=False):
    """Positions, teammates' pitch control and dragged-defender arrows at index i, in the attacking frame."""
    trk, g = ctx.trk, ctx.grid
    st = frame_state(trk, i, run.team_id)
    j = int(np.flatnonzero(trk.player_ids == run.player_id)[0])
    att = np.array([k for k in st["att"] if k != j])
    P, V, ball = st["pos"], st["vel"], st["ball"]
    pc = pitch_control(P[att], V[att], P[st["dfn"]], V[st["dfn"]], ball, g.points)
    drag_cols = [k for k in st["dfn"] if trk.player_ids[k] in set(run.dragged_ids)
                 and ctx.role.get(trk.player_ids[k]) != "GK"]
    a, e = int(run.idx_start), int(run.idx_end)
    exp = expected_from_start(ctx, drag_cols, i, run.team_id, a, st) if drag_cols else np.zeros((0, 2))
    trail = trk.pos[a:min(i, e) + 1, j] * st["sign"] if i >= a else np.zeros((0, 2))
    scene = dict(P=P, V=V, att=st["att"], dfn=st["dfn"], ball=ball, runner=P[j], pc=pc, trail=trail,
                 drag_now=P[drag_cols] if drag_cols else np.zeros((0, 2)), drag_exp=exp)
    if with_created:
        scene["created"] = np.zeros(len(g.points))
        if drag_cols:
            Dr, Dv = P[st["dfn"]].copy(), V[st["dfn"]].copy()
            sel = np.isin(st["dfn"], drag_cols)
            ok = ~np.isnan(exp[:, 0])
            Dr[np.flatnonzero(sel)[ok]], Dv[np.flatnonzero(sel)[ok]] = exp[ok], 0
            scene["created"] = (pc - pitch_control(P[att], V[att], Dr, Dv, ball, g.points)) * keeper_mask(ctx, st)
    return scene

def designed_map(ctx, run, i):
    """Attacking-only lens at full resolution: space the mover vacates relative to his expected spot, weighted by how
    well his teammates can reach it (no defenders). Same formula as in score_run, on the 2 m grid."""
    trk, pts = ctx.trk, ctx.grid.points
    st = frame_state(trk, i, run.team_id)
    j = int(np.flatnonzero(trk.player_ids == run.player_id)[0])
    att = np.array([k for k in st["att"] if k != j])
    P, V, ball = st["pos"], st["vel"], st["ball"]
    Er = ctx.expected([j], "in", ball, trk.phase[i], P)[0]
    if np.isnan(Er[0]) or len(att) == 0:
        return np.zeros(len(pts))
    i_exp = influence(Er[None], np.zeros((1, 2)), ball, pts)[0]
    i_act = influence(P[[j]], V[[j]], ball, pts)[0]
    team_use = 1 - np.exp(-influence(P[att], V[att], ball, pts).sum(0))
    return np.clip(i_exp - i_act, 0, None) * team_use * keeper_mask(ctx, st)

def pass_cutoff(ctx, run):
    """Index of the first pass by the movement's team from the start of the movement (None if there isn't one in the
    data). Space, prime areas and arrows are only computed up to here: once the ball is played it's a new situation."""
    trk = ctx.trk
    if "PASSES" not in globals() or not len(PASSES):
        return None
    f0 = trk.frames[int(run.idx_start)]
    p = PASSES[(PASSES.match_id == run.match_id) & (PASSES.team_id == run.team_id) & (PASSES.frame_pass >= f0)]
    if not len(p):
        return None
    i = int(trk.idx(int(p.frame_pass.min())))
    return i if i >= 0 else None

def pass_info(ctx, run):
    """The first pass after the movement starts: index, passer, receiver and target (attacking frame)."""
    trk = ctx.trk
    if "PASSES" not in globals() or not len(PASSES):
        return None
    f0 = trk.frames[int(run.idx_start)]
    p = PASSES[(PASSES.match_id == run.match_id) & (PASSES.team_id == run.team_id)
               & (PASSES.frame_pass >= f0)].sort_values("frame_pass")
    if not len(p):
        return None
    r = p.iloc[0]
    i = int(trk.idx(int(r.frame_pass)))
    if i < 0:
        return None
    return dict(idx=i, passer=int(r.player_id), receiver=int(r.target_id), target=np.array([r.target_x, r.target_y]),
                completed=bool(r.completed))

def space_peak(ctx, run, step: int = 2):
    """Frame index where the space opened for teammates is largest (value-weighted), from movement start to
    PEAK_SEARCH_S after it ends — but never after the ball is played."""
    trk = ctx.trk
    a, e = int(run.idx_start), int(run.idx_end)
    hi = min(e + int(PEAK_SEARCH_S * FPS), len(trk.frames) - 1)
    cut = pass_cutoff(ctx, run)
    if cut is not None:
        hi = max(min(hi, cut), a)
    idxs = np.arange(a, hi + 1, step)
    idxs = idxs[trk.period[idxs] == trk.period[a]]
    vals = [float((np.clip(run_scene(ctx, run, i, with_created=True)["created"], 0, None) * ctx.value_grid).sum())
            for i in idxs]
    k = int(np.argmax(vals)) if len(vals) else 0
    return (int(idxs[k]) if len(idxs) else e), (vals[k] if vals else 0.0)

def pad_window(trk, lo, hi, ref):
    """Widen a viewing window [lo, hi] to at least MIN_VIEW_S, adding PAD_BEFORE_SHARE of the extra context before
    and the rest after (same period as frame `ref`). Viewing only: nothing outside the movement's window is scored."""
    same = np.flatnonzero(trk.period == trk.period[ref])
    need = int(MIN_VIEW_S * FPS) - (hi - lo + 1)
    if need > 0:
        before = int(round(need * PAD_BEFORE_SHARE))
        lo, hi = lo - before, hi + (need - before)
        if lo < same[0]:                                 # the period starts: put the rest after
            hi, lo = hi + int(same[0] - lo), int(same[0])
    lo, hi = max(lo, int(same[0])), min(hi, int(same[-1]))
    return int(lo), int(hi)

def view_end(trk, hi, end, cut):
    """End of a viewing window: `hi`, extended to PASS_AFTER_S after the team's next pass (`cut`) only when that pass
    comes within PASS_SHOW_S of the movement's (or play's) `end`."""
    if cut is not None and cut <= end + int(PASS_SHOW_S * FPS):
        hi = max(hi, int(cut + PASS_AFTER_S * FPS))
    return int(min(hi, len(trk.frames) - 1))

def gif_window(ctx, run, peak):
    trk = ctx.trk
    a, e = int(run.idx_start), int(run.idx_end)
    lo = max(a - int(GIF_PRE_S * FPS), 0)
    end = max(e, peak)
    hi = view_end(trk, end + int(GIF_POST_S * FPS), end, pass_cutoff(ctx, run))
    lo, hi = pad_window(trk, lo, hi, a)
    idxs = np.arange(lo, hi + 1)
    return idxs[trk.period[idxs] == trk.period[a]]

def draw_beneficiaries(ax, P, ben, top=TOP_BENEFICIARIES, min_share=MIN_BEN_SHARE):
    """Arrows from each teammate who can use the space to his best spot in it. The main beneficiary is bold."""
    if ben is None:
        return
    rk = ben["ranking"]
    rk = rk[(rk.share >= min_share) | (rk.index == rk.index[0])].head(top)
    for n, r in enumerate(rk.itertuples()):
        pos, tgt = P[int(r.col)], np.array([r.tx, r.ty])
        main = n == 0
        ax.scatter(*pos, s=260 if main else 180, facecolors="none", edgecolors=BEN_C, lw=2.2 if main else 1.4,
                   alpha=1 if main else .75, zorder=5)
        ax.scatter(*tgt, marker="*", s=260 if main else 150, c=BEN_C, edgecolors="white", lw=.8,
                   alpha=1 if main else .75, zorder=6)
        ax.annotate("", xy=tgt, xytext=pos, zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=BEN_C, lw=2.2 if main else 1.4, ls="--",
                                    alpha=1 if main else .75, shrinkA=8, shrinkB=8))
        label = f"{r.name} ({r.share:.1%})"
        ax.annotate(label, pos, xytext=(0, 13), textcoords="offset points", ha="center", color=BEN_C,
                    fontsize=8 if main else 7, weight="bold" if main else "normal", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.75))

def draw_beneficiary(ax, pos, ben):
    """Main beneficiary only (kept so older cells still work)."""
    P = {int(ben["col"]): pos}
    draw_beneficiaries(ax, P, dict(ben, ranking=ben["ranking"].head(1)))

def draw_scene(ax, scene, run, show_arrows=True):
    """Players, runner ring, path and the 'pulled from → ended up' arrows for dragged/drawn defenders."""
    style = KIND_STYLE[run.kind]
    ax.scatter(*scene["P"][scene["att"]].T, c=ATT_C, s=45, zorder=4, edgecolors="white", lw=.5)
    ax.scatter(*scene["P"][scene["dfn"]].T, c=DEF_C, s=45, zorder=4, edgecolors="white", lw=.5)
    if len(scene["trail"]) > 1:
        ax.plot(*scene["trail"].T, c=style["color"], lw=2.5, zorder=3, ls="-" if run.kind == "carry" else "--")
    ax.scatter(*scene["runner"], s=260, facecolors="none", edgecolors="black", lw=2, zorder=5)
    ax.scatter(*scene["ball"], c="black", s=22, zorder=6)
    if show_arrows:
        for e, now in zip(scene["drag_exp"], scene["drag_now"]):
            if np.isnan(e[0]):
                continue
            ax.scatter(*e, s=60, facecolors="none", edgecolors=DEF_C, lw=1.5, zorder=4)
            ax.annotate("", xy=now, xytext=e, zorder=5,
                        arrowprops=dict(arrowstyle="-|>", color=DEF_C, lw=1.8, shrinkA=4, shrinkB=5))

def legend_handles(run):
    style = KIND_STYLE[run.kind]
    pulled = "pulled by the run" if run.kind == "off_ball" else "drawn by the carrier"
    return [Line2D([], [], marker="o", ls="", color=ATT_C, label="team in possession (attacking →)"),
            Line2D([], [], marker="o", ls="", color=DEF_C, label="defending team"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=2, ms=11,
                   label="the runner" if run.kind == "off_ball" else "the ball carrier"),
            Line2D([], [], color=style["color"], lw=2.5, ls="-" if run.kind == "carry" else "--", label=f"path of the {style['label']}"),
            Line2D([], [], marker="o", ls="", mfc="none", mec=DEF_C, ms=8, label="defender's expected spot"),
            Line2D([], [], color=DEF_C, marker=">", lw=1.8, label=f"defender {pulled}: expected spot → where he ended up"),
            Line2D([], [], marker="o", ls="", mfc="none", mec=BEN_C, mew=2, ms=11, label="teammates who can use the space (share)"),
            Line2D([], [], color=BEN_C, ls="--", marker="*", ms=10, lw=2, label="where they should go (best spot)")]

def case_title(ctx, run, i):
    name = mins["name"].get(run.player_id, run.player_id)
    team = team_names.get(run.team_id, "")
    what = KIND_STYLE[run.kind]["label"] if run.kind == "carry" else f"off-ball run ({run.run_type})"
    return (f"{name} ({team}) — {what} | {match_clock(ctx.trk, i)} | "
            f"match {run.match_id} | space created {run.created:.3f}")

def beneficiary_text(ben):
    return (f"Main beneficiary: {ben['name']} — {ben['share']:.1%} of the usable space, best spot {ben['dist_m']:.0f} m "
            f"away (~{ben['time_s']:.1f} s), {ben['control']:.1%} attacking control there, nearest defender "
            f"{ben['nearest_def_m']:.0f} m, {ben['ease']:.1%} chance to get there first")

def wrap_lines(*lines, width=110):
    return "\n".join(textwrap.fill(l, width) for l in lines if l)

def plot_run_case(run, ctx=None, save=True, peak=None):
    """Three panels at the moment the opened space is largest."""
    ctx = ctx or build_ctx(run.match_id)
    g = ctx.grid
    if peak is None:
        peak, _ = space_peak(ctx, run)
    sc = run_scene(ctx, run, peak, with_created=True)
    created = sc["created"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
    panels = [(sc["pc"], "RdBu_r", 0, 1, "Teammates' pitch control (red = attacking team)"),
              (np.clip(created, 0, None) * ctx.value_grid, "Greens", 0, None,
               f"Space created for teammates — at its largest ({match_clock(ctx.trk, peak)})"),
              (designed_map(ctx, run, peak) * ctx.value_grid, "Purples", 0, None, "Designed space (attacking-only lens)")]
    ben = find_beneficiary(ctx, run, peak, created)
    vac = vacated_check(ctx, run, peak=peak, sc=sc, ben=ben)
    for ax, (m, cmap, lo, hi, title) in zip(axes, panels):
        draw_pitch(ax)
        shape = (g.ny, g.nx) if m.size == g.nx * g.ny else (COARSE.ny, COARSE.nx)
        ax.imshow(m.reshape(shape), origin="lower", extent=[-52.5, 52.5, -34, 34], cmap=cmap, alpha=.75,
                  vmin=lo, vmax=hi if hi is not None else max(np.nanmax(m), 1e-9))
        draw_scene(ax, sc, run)
        if ax is not axes[2]:      # the attacking-only lens has no defenders to beat
            draw_beneficiaries(ax, sc["P"], ben)
            draw_cover(ax, vac)
        ax.set_title(title, fontsize=10)
    fig.legend(handles=legend_handles(run), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(wrap_lines(case_title(ctx, run, peak), beneficiary_text(ben) if ben else "", cover_text(vac),
                            width=160), fontsize=11)
    fig.subplots_adjust(bottom=0.12, top=0.86)
    if save:
        (FIG_DIR / "cases").mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / "cases" / f"{run.kind}_{run.match_id}_{run.frame_end}.png", dpi=150, bbox_inches="tight")
    plt.show()
    return ctx, ben

def frame_sequence(idxs, a, peak, with_peak_pause=True):
    """Frames to draw, with holds at the start of the movement and at the peak."""
    seq = []
    for i in idxs:
        seq.append((int(i), None))
        if i == a:
            seq += [(int(i), "movement starts")] * int(PAUSE_START_S * FPS)
        if with_peak_pause and i == peak:
            seq += [(int(i), "PAUSED — space at its largest: where teammates should go")] * int(PAUSE_PEAK_S * FPS)
    return seq

COVER_R = 6.0

COVER_T = 1.5

def vacated_check(ctx, run, peak=None, sc=None, ben="compute") -> dict:
    """Does the space open where a dragged defender should have been? At the peak moment, the best opened spot must be
    within VACATED_R of a dragged defender's expected spot (one he has left), and so must the main beneficiary's target
    if there is one."""
    if peak is None:
        peak, _ = space_peak(ctx, run)
    if sc is None:
        sc = run_scene(ctx, run, peak, with_created=True)
    out = dict(vacated=False, peak=peak, space_to_spot=np.nan, target_to_spot=np.nan, ben=None, spot=None,
               defenders_near=0, attackers_near=0, cover="none")
    exp, now = sc["drag_exp"], sc["drag_now"]
    if not len(exp):
        return out
    ok = ~np.isnan(exp[:, 0]) & (np.linalg.norm(now - exp, axis=1) >= DRAG_MIN_DEV)
    gain = np.clip(sc["created"], 0, None) * ctx.value_grid
    if not ok.any() or gain.sum() <= 0:
        return out
    spots = exp[ok]
    hot = ctx.grid.points[int(np.argmax(gain))]
    out["space_to_spot"] = float(np.linalg.norm(spots - hot, axis=1).min())
    if isinstance(ben, str):
        ben = find_beneficiary(ctx, run, peak, sc["created"])
    out["ben"] = ben
    if ben is not None:
        out["target_to_spot"] = float(np.linalg.norm(spots - ben["target"], axis=1).min())
    # Is the vacated spot still covered? Count defenders standing within COVER_R of it, and teammates (not the mover
    # or the keeper) who can get there within COVER_T. Covered = defenders there and no overload.
    spot = spots[int(np.argmin(np.linalg.norm(spots - hot, axis=1)))]
    out["spot"] = spot
    trk = ctx.trk
    st = frame_state(trk, peak, run.team_id)
    P, V = st["pos"], st["vel"]
    n_def = int((np.linalg.norm(P[st["dfn"]] - spot, axis=1) <= COVER_R).sum())
    mates = np.array([k for k in st["att"] if trk.player_ids[k] != run.player_id
                      and ctx.role.get(trk.player_ids[k]) != "GK"])
    n_att = int((arrival_times(P[mates], V[mates], spot[None])[:, 0] <= COVER_T).sum()) if len(mates) else 0
    out["defenders_near"], out["attackers_near"] = n_def, n_att
    out["cover"] = "clear" if n_def == 0 else ("overload" if n_att > n_def else "covered")
    out["vacated"] = bool(out["space_to_spot"] <= VACATED_R
                          and (ben is None or out["target_to_spot"] <= VACATED_R)
                          and out["cover"] != "covered")
    return out

def cover_text(v):
    if v.get("spot") is None:
        return ""
    d, a = v["defenders_near"], v["attackers_near"]
    verdict = {"clear": "vacated spot is clear", "overload": "OVERLOAD — more attackers than defenders can get there",
               "covered": "COVERED — defenders still hold the spot"}[v["cover"]]
    return f"Vacated spot: {d} defender(s) within {COVER_R:.0f} m, {a} teammate(s) within {COVER_T:.1f} s — {verdict}"

def draw_cover(ax, v):
    if v.get("spot") is None:
        return
    color = {"clear": BEN_C, "overload": "#9467bd", "covered": "#7f7f7f"}[v["cover"]]
    ax.add_patch(plt.Circle(tuple(v["spot"]), COVER_R, fill=False, ls=":", lw=1.6, color=color, zorder=3))

def filter_vacated(df: pd.DataFrame) -> pd.DataFrame:
    """Keep movements whose space opens at a vacated defender spot (checked match by match; order preserved)."""
    if not len(df):
        return df.assign(space_to_spot=[], target_to_spot=[])
    keep = {}
    for mid, g in df.groupby("match_id", sort=False):
        ctx = build_ctx(mid)
        for run in g.itertuples():
            v = vacated_check(ctx, run)
            if v["vacated"]:
                keep[run.Index] = v
    out = df.loc[[k for k in df.index if k in keep]].copy()
    out["space_to_spot"] = [keep[k]["space_to_spot"] for k in out.index]
    out["target_to_spot"] = [keep[k]["target_to_spot"] for k in out.index]
    out["cover"] = [keep[k]["cover"] for k in out.index]
    print(f"Vacated-spot filter: {len(out)} of {len(df)} movements kept "
          f"(clear {sum(v['cover'] == 'clear' for v in keep.values())}, "
          f"overload {sum(v['cover'] == 'overload' for v in keep.values())})")
    return out

LIVE_MIN_FRAC = 0.2

LIVE_SMOOTH = 0.35

def animate_run(run, ctx=None, fname=None):
    """GIF: 2.5 s of build-up, the movement, a pause when the opened space is largest, then 3 s of what happened next.
    The green layer is the space opened for teammates on every frame, and the arrows follow the best spots to move to
    as that space shifts (smoothed so they don't jitter)."""
    ctx = ctx or build_ctx(run.match_id)
    trk, g = ctx.trk, ctx.grid
    a, e = int(run.idx_start), int(run.idx_end)
    peak, _ = space_peak(ctx, run)
    idxs = gif_window(ctx, run, peak)
    pinfo = pass_info(ctx, run)
    cut = pinfo["idx"] if pinfo else None
    seq = []
    for k_i, lab in frame_sequence(idxs, a, peak):
        seq.append((k_i, lab))
        if cut is not None and k_i == cut and lab is None:
            seq += [(k_i, "BALL PLAYED — the play continues; space is no longer computed")] * FPS
    scenes, bens = {}, {}
    for i in idxs:                                   # precompute so the color scale is fixed across the GIF
        i = int(i)
        scenes[i] = run_scene(ctx, run, i, with_created=True)
    gains = {i: np.clip(sc["created"], 0, None) * ctx.value_grid for i, sc in scenes.items()}
    gmax = max(float(gm.max()) for gm in gains.values()) or 1e-12
    gpeak = float(gains[peak].sum()) if peak in gains else max(float(gm.sum()) for gm in gains.values())
    smooth = {}
    for i in sorted(scenes):
        if i < a or (cut is not None and i > cut) or gains[i].sum() < LIVE_MIN_FRAC * gpeak:
            continue
        ben = find_beneficiary(ctx, run, i, scenes[i]["created"])
        if ben is None:
            continue
        rk = ben["ranking"].copy()
        for r in rk.itertuples():                    # smooth each teammate's target across frames
            prev = smooth.get(r.player_id)
            if prev is not None:
                rk.at[r.Index, "tx"] = prev[0] + LIVE_SMOOTH * (r.tx - prev[0])
                rk.at[r.Index, "ty"] = prev[1] + LIVE_SMOOTH * (r.ty - prev[1])
            smooth[r.player_id] = (rk.at[r.Index, "tx"], rk.at[r.Index, "ty"])
        ben = dict(ben, ranking=rk, target=np.array([rk.iloc[0].tx, rk.iloc[0].ty]))
        bens[i] = ben
    ben_peak = bens.get(peak)
    fig, ax = plt.subplots(figsize=(10, 7.8))
    shown = np.zeros(len(g.points))

    def draw(k):
        i, label = seq[k]
        sc = scenes[i]
        ax.clear()
        draw_pitch(ax)
        ax.imshow(sc["pc"].reshape(g.ny, g.nx), origin="lower", extent=[-52.5, 52.5, -34, 34], cmap="RdBu_r",
                  vmin=0, vmax=1, alpha=.35)
        live = i >= a and (cut is None or i <= cut)
        if live:
            ax.imshow(np.ma.masked_less(gains[i], 0.05 * gmax).reshape(g.ny, g.nx), origin="lower",
                      extent=[-52.5, 52.5, -34, 34], cmap="Greens", vmin=0, vmax=gmax, alpha=.8)
        draw_scene(ax, sc, run, show_arrows=live)
        if cut is not None and i >= cut:
            ax.scatter(*pinfo["target"], marker="X", s=140, c="black", zorder=8)
        ben = bens.get(i)
        if ben is not None:
            draw_beneficiaries(ax, sc["P"], ben)
        stage = ("before" if i < a else ("during" if i <= e else "after")) + f" the {KIND_STYLE[run.kind]['label']}"
        if cut is not None and i > cut:
            stage = "after the pass — how the play panned out (no space computed)"
        elif i < peak:
            stage += f" — space peaks in {(peak - i) / FPS:.1f} s"
        ax.set_title(wrap_lines(case_title(ctx, run, i), stage, beneficiary_text(ben) if ben else ""), fontsize=8.5)
        if label:
            ax.text(0, 33, label, ha="center", va="top", fontsize=10, weight="bold", color="black",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#fff3b0", ec="#c9a400"))
        ax.legend(handles=legend_handles(run) + [Line2D([], [], marker="s", ls="", color="#41ab5d",
                                                        label="space opened for teammates (live)")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.5, frameon=False)

    anim = animation.FuncAnimation(fig, draw, frames=len(seq), interval=100)
    (FIG_DIR / "cases").mkdir(exist_ok=True)
    out = FIG_DIR / "cases" / (fname or f"{run.kind}_{run.match_id}_{run.frame_end}.gif")
    anim.save(out, writer=animation.PillowWriter(fps=10))
    plt.close(fig)
    return out

def pick_cases(runs: pd.DataFrame, n: int = 10, per_kind=(5, 5), max_per_player: int = 1) -> pd.DataFrame:
    """Top movements by space created in the opponent's half, split between off-ball runs and carries."""
    key = "created_opp_half" if "created_opp_half" in runs else "created"
    pool = runs[(runs.n_dragged > 0) & (runs[key] > 0)].sort_values(key, ascending=False)
    picks = []
    for kind, k in zip(("off_ball", "carry"), per_kind):
        sub = pool[pool.kind == kind]
        picks.append(sub.groupby("player_id").head(max_per_player).head(k))
    out = pd.concat(picks)
    if len(out) < n:   # top up from whichever kind has more cases
        out = pd.concat([out, pool.drop(out.index).groupby("player_id").head(max_per_player).head(n - len(out))])
    return out.head(n)

def build_team_plays(runs: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    """Group movements into team plays. Within one match and one team, movements are taken in order of their start;
    each movement's analysis ends at the team's first pass after it starts (or PEAK_SEARCH_S after it ends, if no pass).
    A movement joins the current play if it starts within TEAMPLAY_JOIN_S of the play's end and before the play's
    first pass; otherwise it starts a new play. Different teams never share a play."""
    rows = []
    P = passes.sort_values("frame_pass") if len(passes) else passes
    for (mid, team), g in runs[runs.role != "GK"].sort_values("frame_start").groupby(["match_id", "team_id"]):
        tp = P[(P.match_id == mid) & (P.team_id == team)].frame_pass.values if len(P) else np.array([])
        cur = None
        for k, r in zip(g.index, g.itertuples()):
            nxt = tp[tp >= r.frame_start]
            pass_f = int(nxt[0]) if len(nxt) else None
            end = min(pass_f, r.frame_end + int(PEAK_SEARCH_S * FPS)) if pass_f is not None \
                else r.frame_end + int(PEAK_SEARCH_S * FPS)
            if (cur is not None and r.period == cur["period"]
                    and r.frame_start <= cur["frame_end"] + int(TEAMPLAY_JOIN_S * FPS)
                    and (cur["pass_frame"] is None or r.frame_start < cur["pass_frame"])):
                cur["members"].append(k)
                cur["frame_end"] = max(cur["frame_end"], end)
                if cur["pass_frame"] is not None:
                    cur["frame_end"] = min(cur["frame_end"], cur["pass_frame"])
            else:
                cur = dict(match_id=int(mid), team_id=int(team), period=int(r.period), frame_start=int(r.frame_start),
                           frame_end=int(end), pass_frame=pass_f, members=[k])
                rows.append(cur)
    out = pd.DataFrame(rows)
    if len(out):
        ab = runs["abnormal"] if "abnormal" in runs else pd.Series(True, index=runs.index)
        out["n_moves"] = out.members.apply(lambda m: int(ab.loc[m].sum()))
        out["movers"] = out.members.apply(lambda m: sorted(set(int(p) for p in runs.loc[m, "player_id"])))
        out["n_dragged"] = out.members.apply(lambda m: int(runs.loc[m, "n_dragged"].sum()))
        out["space"] = out.members.apply(lambda m: float(runs.loc[m, "created_opp_half"].clip(lower=0).sum()))
        out["attacking_half"] = out.members.apply(lambda m: bool(runs.loc[m, "attacking_half"].any()))
        out["phase"] = out.members.apply(lambda m: runs.loc[m[0], "phase"])
    return out

def team_scene(ctx, tp, i, with_created=True):
    """One frame of a team play, in the attacking frame of the team in possession: every mover active so far, every
    defender a mover has pulled (credited in scoring) with his expected spot, and the space all of those pulls open
    together for the players who are NOT movers."""
    trk, g = ctx.trk, ctx.grid
    team = int(tp["team_id"])
    st = frame_state(trk, i, team)
    P, V, ball = st["pos"], st["vel"], st["ball"]
    f = trk.frames[i]
    # Only abnormal movements count as movers: players just moving up with their team are ordinary teammates here
    started = [k for k in tp["members"] if RUNS.at[k, "frame_start"] <= f and bool(RUNS.at[k, "abnormal"])]
    movers = set(int(RUNS.at[k, "player_id"]) for k in started)
    pulled_by, since = {}, {}
    for k in started:
        for d in RUNS.at[k, "dragged_ids"]:
            pulled_by.setdefault(int(d), int(RUNS.at[k, "player_id"]))
            since[int(d)] = min(since.get(int(d), i), int(trk.idx(int(RUNS.at[k, "frame_start"]))))
    drag_cols = [k for k in st["dfn"] if int(trk.player_ids[k]) in pulled_by
                 and ctx.role.get(trk.player_ids[k]) != "GK" and not np.isnan(P[k, 0])]
    # Who really pulled each one: the mover whose movement best explains it, the player on the ball (pressing), or
    # nobody (he didn't track back). The space stays the same; only the credit and the arrows change.
    kinds = {}
    if ATTRIBUTE_PULLS:
        pid_col = {int(trk.player_ids[k]): k for k in st["att"]}
        cand = [pid_col[m] for m in movers if m in pid_col]
        car = ball_carrier(st, trk)
        for k in drag_cols:
            d = int(trk.player_ids[k])
            who, kind = attribute_pull(ctx, team, k, cand, since[d], i, pid_col.get(car))
            kinds[d] = kind
            if who is not None:
                pulled_by[d] = who
    exp = ctx.expected(drag_cols, "out", ball, trk.phase[i], P) if drag_cols else np.zeros((0, 2))
    # ...carrying each one's offset from when the first movement that pulled him began (see start_offset)
    for n, k in enumerate(drag_cols):
        exp[n] = on_pitch(exp[n] + start_offset(ctx, [k], since[int(trk.player_ids[k])], team)[0])
    others = np.array([k for k in st["att"] if int(trk.player_ids[k]) not in movers])
    pc = pitch_control(P[others], V[others], P[st["dfn"]], V[st["dfn"]], ball, g.points) if len(others) \
        else np.zeros(len(g.points))
    scene = dict(P=P, att=st["att"], dfn=st["dfn"], ball=ball, pc=pc, movers=movers,
                 drag=[(int(trk.player_ids[k]), exp[n], P[k], pulled_by[int(trk.player_ids[k])])
                       for n, k in enumerate(drag_cols) if not np.isnan(exp[n, 0])],
                 drag_kind={d: kinds.get(d, "pulled") for d in pulled_by})
    if with_created:
        scene["created"] = np.zeros(len(g.points))
        ok = [n for n in range(len(drag_cols)) if not np.isnan(exp[n, 0])]
        if ok and len(others):
            Dr, Dv = P[st["dfn"]].copy(), V[st["dfn"]].copy()
            for n in ok:
                q = int(np.flatnonzero(st["dfn"] == drag_cols[n])[0])
                Dr[q], Dv[q] = exp[n], 0
            scene["created"] = ((pc - pitch_control(P[others], V[others], Dr, Dv, ball, g.points))
                                * keeper_mask(ctx, st))
    return scene

def team_created_without(ctx, tp, i, scene, pid):
    """The space a team play opens at frame i from every pull except the ones made by mover `pid`."""
    trk, g = ctx.trk, ctx.grid
    st = frame_state(trk, i, int(tp["team_id"]))
    P, V, ball = st["pos"], st["vel"], st["ball"]
    others = np.array([k for k in st["att"] if int(trk.player_ids[k]) not in scene["movers"]])
    keep = [(d, ex) for d, ex, _, m in scene["drag"] if m != pid]
    if not keep or not len(others):
        return np.zeros(len(g.points))
    ids = trk.player_ids[st["dfn"]]
    Dr, Dv = P[st["dfn"]].copy(), V[st["dfn"]].copy()
    for d, ex in keep:
        q = np.flatnonzero(ids == d)
        if len(q):
            Dr[q[0]], Dv[q[0]] = ex, 0
    return (scene["pc"] - pitch_control(P[others], V[others], Dr, Dv, ball, g.points)) * keeper_mask(ctx, st)

def team_play_beneficiaries(ctx, tp, i, created, movers, scene=None, **kw):
    """Who should run into the space at frame i of a team play. A mover is never suggested for space his own pulls
    opened: one player opens the space, a teammate uses it. Movers who pulled nobody are judged on all of the space;
    a mover who pulled a defender is judged only on the space the other movers' pulls opened. Center-backs and
    keepers are never suggested. Without `scene`, every mover is left out (the original rule)."""
    pseudo = SimpleNamespace(team_id=int(tp["team_id"]), player_id=-1, match_id=int(tp["match_id"]))
    if scene is None:
        return find_beneficiary(ctx, pseudo, i, created, exclude_pids=movers, **kw)
    trk = ctx.trk
    pullers = sorted({int(m) for *_, m in scene["drag"]})
    on_pitch = [int(trk.player_ids[k]) for k in frame_state(trk, i, int(tp["team_id"]))["att"]]
    found = [find_beneficiary(ctx, pseudo, i, created, exclude_pids=pullers, **kw)]
    for pid in pullers:
        if pid not in on_pitch:
            continue
        cm = team_created_without(ctx, tp, i, scene, pid)
        if np.clip(cm, 0, None).sum() > 0:
            found.append(find_beneficiary(ctx, pseudo, i, cm, exclude_pids=[q for q in on_pitch if q != pid], **kw))
    found = [b for b in found if b is not None]
    if not found:
        return None
    # ranked by space x quality of the pass (pass chance x keep chance), as for single movements
    ranking = (pd.concat([b["ranking"] for b in found]).sort_values("rank", ascending=False)
               .drop_duplicates("player_id"))
    ranking["share"] = ranking.benefit / max(ranking.benefit.sum(), 1e-12)
    top = ranking.iloc[0]
    pockets = []
    for pk in sorted((pk for b in found for pk in b.get("pockets", [])), key=lambda pk: -pk["score"]):
        if all(np.hypot(pk["cx"] - q["cx"], pk["cy"] - q["cy"]) > 8 and pk["player_id"] != q["player_id"]
               for q in pockets):
            pockets.append(pk)
    stack = np.vstack([b["usable"] for b in found])
    owners = np.vstack([b["owner"] for b in found])
    pick = np.argmax(stack, axis=0)
    return dict(col=int(top.col), player_id=int(top.player_id), name=top["name"], target=np.array([top.tx, top.ty]),
                benefit=float(top.benefit), share=float(top.share), time_s=float(top.time_s), ease=float(top.ease),
                dist_m=float(top.dist_m), control=float(top.control_at_spot), nearest_def_m=float(top.nearest_def_m),
                ranking=ranking, frame_idx=int(i), usable=stack.max(0), owner=owners[pick, np.arange(stack.shape[1])],
                contested=bool(top.contested), pockets=pockets[:MAX_POCKETS],
                pocket_quality=found[0].get("pocket_quality", []), usable_value=found[0].get("usable_value", 0.0),
                space_value=found[0].get("space_value", 0.0), room_m2=float(top.room_m2), tight=bool(top.tight))

OVERLAP_MIN = 0.25

PRIME_WINDOW_FRAC = 0.5

GOLD = "#c98a00"

def lens_series(ctx, run, idxs):
    """Scene, real-space and designed-space maps for every frame in idxs."""
    scenes, real, designed = {}, {}, {}
    for i in idxs:
        sc = run_scene(ctx, run, int(i), with_created=True)
        scenes[int(i)] = sc
        real[int(i)] = np.clip(sc["created"], 0, None) * ctx.value_grid
        designed[int(i)] = designed_map(ctx, run, int(i)) * ctx.value_grid
    return scenes, real, designed

def overlap_analysis(ctx, run):
    a = int(run.idx_start)
    peak, _ = space_peak(ctx, run)
    idxs = gif_window(ctx, run, peak)
    scenes, real, designed = lens_series(ctx, run, idxs)
    dmax = max(float(d.max()) for d in designed.values()) or 1e-12
    rmax = max(float(r.max()) for r in real.values()) or 1e-12
    O = {i: np.minimum(designed[i] / dmax, real[i] / rmax) for i in scenes}
    score = pd.Series({i: float(O[i].sum() * ctx.grid.cell_area) for i in scenes}).sort_index()
    cut = pass_cutoff(ctx, run)
    if cut is not None:                                    # nothing model-based after the ball is played
        score = score[score.index <= max(cut, a)]
    search = score[score.index >= a]                      # the prime moment can't come before the movement starts
    prime = int(search.idxmax()) if len(search) else int(score.idxmax())
    pmax = float(score[prime])
    w0 = w1 = prime
    if pmax > 0:
        keys = list(score.index)
        k = keys.index(prime)
        while k - 1 >= 0 and score[keys[k - 1]] >= PRIME_WINDOW_FRAC * pmax:
            k -= 1
        w0 = keys[k]
        k = keys.index(prime)
        while k + 1 < len(keys) and score[keys[k + 1]] >= PRIME_WINDOW_FRAC * pmax:
            k += 1
        w1 = keys[k]
    ben = find_beneficiary(ctx, run, prime, O[prime]) if pmax > 0 else None
    target = ctx.grid.points[int(np.argmax(O[prime]))] if pmax > 0 else None
    return dict(idxs=idxs, scenes=scenes, real=real, designed=designed, dmax=dmax, rmax=rmax, O=O, score=score,
                prime=prime, w0=w0, w1=w1, pmax=pmax, ben=ben, target=target, cut=cut)

def pass_timing(ctx, run, ov):
    """First pass by the movement's team after it starts: early / on time / late vs the prime window, and whether it
    went into prime space."""
    trk = ctx.trk
    f_from, f_to = trk.frames[int(run.idx_start)], trk.frames[int(ov["idxs"][-1])]
    p = PASSES[(PASSES.match_id == run.match_id) & (PASSES.team_id == run.team_id)
               & PASSES.frame_pass.between(f_from, f_to)].sort_values("frame_pass")
    if not len(p):
        return dict(timing="no pass", into_prime=False, pass_idx=None)
    r = p.iloc[0]
    i_p = int(trk.idx(int(r.frame_pass)))
    if i_p < 0:
        return dict(timing="no pass", into_prime=False, pass_idx=None)
    if ov["pmax"] <= 0:
        timing = "no prime space"
    else:
        timing = "early" if i_p < ov["w0"] else ("on time" if i_p <= ov["w1"] else "late")
    tgt = np.array([r.target_x, r.target_y])
    o_ref = ov["O"][ov["prime"]]
    into = bool(ov["pmax"] > 0 and o_ref[ctx.grid.cell(tgt)[0]] / max(o_ref.max(), 1e-12) >= OVERLAP_MIN)
    return dict(timing=timing, into_prime=into, pass_idx=i_p, passer=int(r.player_id), target_xy=tgt,
                completed=bool(r.completed), receiver=int(r.target_id))

def timing_text(pt):
    if pt["pass_idx"] is None:
        return "no pass during the play"
    return (f"ball played {pt['timing']}" + (", into prime space" if pt["into_prime"] else ", not into prime space")
            + (" (completed)" if pt["completed"] else " (not completed)"))

def show_map(ax, m, cmap, vmax, alpha=.8, floor=0.05):
    shown = np.ma.masked_less(m, floor * vmax)
    ax.imshow(shown.reshape(ax._grid_ny, ax._grid_nx), origin="lower", extent=[-52.5, 52.5, -34, 34], cmap=cmap,
              vmin=0, vmax=vmax, alpha=alpha)

def plot_overlap_case(run, ctx, ov, pt, out):
    """Designed space, real space and their overlap at the prime moment."""
    g, i = ctx.grid, ov["prime"]
    sc = ov["scenes"][i]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
    panels = [(ov["designed"][i] / ov["dmax"], "Purples", "Designed space (attacking-only lens)"),
              (ov["real"][i] / ov["rmax"], "Greens", "Real space (defense-aware lens)"),
              (ov["O"][i], "YlOrBr", "Overlap = prime space: designed AND open")]
    for ax, (m, cmap, title) in zip(axes, panels):
        ax._grid_ny, ax._grid_nx = g.ny, g.nx
        draw_pitch(ax)
        show_map(ax, m, cmap, 1.0)
        draw_scene(ax, sc, run)
        if ax is axes[2] and ov["ben"] is not None:
            draw_beneficiaries(ax, sc["P"], ov["ben"])
        if pt["pass_idx"] is not None and ax is axes[2]:
            ax.scatter(*pt["target_xy"], marker="X", s=140, c="black", zorder=8)
        ax.set_title(title, fontsize=10)
    fig.legend(handles=legend_handles(run) + [Line2D([], [], marker="X", ls="", color="black", ms=9,
                                                     label="where the ball actually went")],
               loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle(wrap_lines(case_title(ctx, run, i),
                            f"Prime moment {match_clock(ctx.trk, i)}, window {(ov['w1'] - ov['w0']) / FPS:.1f} s | "
                            + timing_text(pt), width=160), fontsize=11)
    fig.subplots_adjust(bottom=0.13, top=0.86)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)

def animate_overlap(run, ctx, ov, pt, out):
    """Model GIF: build-up, movement, pause at the prime moment (gold = prime space, arrows = who should go there),
    a hold when the ball is played, then what happened next."""
    trk, g = ctx.trk, ctx.grid
    a, e, prime = int(run.idx_start), int(run.idx_end), ov["prime"]
    i_p = pt["pass_idx"]
    seq = []
    for i in ov["idxs"]:
        i = int(i)
        seq.append((i, None))
        if i == a:
            seq += [(i, "movement starts")] * int(PAUSE_START_S * FPS)
        if i == prime and ov["pmax"] > 0:
            seq += [(i, "PAUSED — prime moment: designed and real space overlap (gold)")] * int(PAUSE_PEAK_S * FPS)
        if i_p is not None and i == i_p:
            seq += [(i, f"BALL PLAYED — {pt['timing']}" + (", into prime space" if pt["into_prime"] else "")
                     + " — analysis stops here")] * FPS
    fig, ax = plt.subplots(figsize=(10, 7.8))
    ax._grid_ny, ax._grid_nx = g.ny, g.nx

    def draw(k):
        i, label = seq[k]
        sc = ov["scenes"].get(i) or run_scene(ctx, run, i)
        ax.clear()
        ax._grid_ny, ax._grid_nx = g.ny, g.nx
        draw_pitch(ax)
        ax.imshow(sc["pc"].reshape(g.ny, g.nx), origin="lower", extent=[-52.5, 52.5, -34, 34], cmap="RdBu_r",
                  vmin=0, vmax=1, alpha=.35)
        live = i >= a and (ov["cut"] is None or i <= ov["cut"])
        if i in ov["O"] and live:
            show_map(ax, ov["O"][i], "YlOrBr", 1.0, alpha=.85, floor=0.1)
        draw_scene(ax, sc, run, show_arrows=live)
        if live and i >= prime and ov["ben"] is not None:
            draw_beneficiaries(ax, sc["P"], ov["ben"])
        if i_p is not None and i >= i_p:
            ax.scatter(*pt["target_xy"], marker="X", s=140, c="black", zorder=8)
        stage = ("before" if i < a else ("during" if i <= e else "after")) + f" the {KIND_STYLE[run.kind]['label']}"
        if ov["cut"] is not None and i > ov["cut"]:
            stage = "after the pass — how the play panned out (no prime space computed)"
        elif ov["pmax"] > 0 and i < prime:
            stage += f" — prime moment in {(prime - i) / FPS:.1f} s"
        extra = ""
        if i >= prime and ov["pmax"] > 0:
            extra = f"Prime window {(ov['w1'] - ov['w0']) / FPS:.1f} s | " + timing_text(pt)
        ax.set_title(wrap_lines(case_title(ctx, run, i), stage, extra), fontsize=8.5)
        if label:
            ax.text(0, 33, label, ha="center", va="top", fontsize=10, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#fff3b0", ec="#c9a400"))
        ax.legend(handles=legend_handles(run) + [Line2D([], [], marker="s", ls="", color=GOLD, label="prime space (overlap)"),
                                                 Line2D([], [], marker="X", ls="", color="black", label="where the ball went")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.5, frameon=False)

    anim = animation.FuncAnimation(fig, draw, frames=len(seq), interval=100)
    anim.save(out, writer=animation.PillowWriter(fps=10))
    plt.close(fig)

def animate_blind(run, ctx, out, cid):
    """Same window as the model GIF, with every model output hidden and no pause at the model's peak."""
    trk, g = ctx.trk, ctx.grid
    a, e = int(run.idx_start), int(run.idx_end)
    peak, _ = space_peak(ctx, run)
    seq = frame_sequence(gif_window(ctx, run, peak), a, peak, with_peak_pause=False)
    fig, ax = plt.subplots(figsize=(10, 7))
    scenes = {}

    def draw(k):
        i, label = seq[k]
        if i not in scenes:
            scenes[i] = run_scene(ctx, run, i)
        sc = scenes[i]
        ax.clear()
        draw_pitch(ax)
        ax.imshow(sc["pc"].reshape(g.ny, g.nx), origin="lower", extent=[-52.5, 52.5, -34, 34], cmap="RdBu_r",
                  vmin=0, vmax=1, alpha=.55)
        draw_scene(ax, sc, run, show_arrows=False)
        stage = "before" if i < a else ("during" if i <= e else "after")
        ax.set_title(f"{cid} (blind) — {KIND_STYLE[run.kind]['label']} | {match_clock(trk, i)} | {stage}", fontsize=9)
        if label:
            ax.text(0, 33, label, ha="center", va="top", fontsize=10, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#fff3b0", ec="#c9a400"))

    anim = animation.FuncAnimation(fig, draw, frames=len(seq), interval=100)
    anim.save(out, writer=animation.PillowWriter(fps=10))
    plt.close(fig)
