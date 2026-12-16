"""Showcase plays as tendencies: is one play a habit of the player, of his team, or a league-wide pattern?

For every play in app/showcase.csv this puts the play next to three levels of context, all from the saved results
(nothing is rescored):

- **The pattern**: every movement in the league with the same shape: carry or off-ball, the lane it starts in (wide,
  half-space, center), and its sideways direction (inward toward the middle, outward toward the touchline, or
  straight). How often that shape pulls a defender and creates space, and where its space opens, against all movements.
- **The player**: how often his movements pull and create space, his space per 30 minutes with the ball and his rank,
  how often he makes this same shape, and where his space opens, against the league.
- **The team**: the team's index in the zone where this play's space opened (1.0 = league average) and the opponent's
  index for conceding there.

Plus two league facts the showcase notes lean on: how often space comes with a negative net (by xThreat value), and
whether passes into created space break the line more often.

    from spacecreation import tendencies
    T, md = tendencies.showcase_context(core)          # core from loader.init(ROOT), all matches loaded

`scripts/showcase_context.py` runs it on its own; notebook 04 runs it in section 9. Writes
data/outputs/zones/showcase_context.md and showcase_context.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import loader, review

PER_MIN = 30
MIN_MINUTES = 90           # minutes with the ball for a player to be ranked (20 in the quick view)
SIDE_M = 3.0               # sideways change (m) that makes a movement inward or outward rather than straight
LONG_S = 4.0               # a movement this long or longer counts as "long developing"
TOL_S = 3                  # showcase clock matched within this many seconds, as in the dashboard
LANE_GROUP = {"left wing": "wide", "right wing": "wide", "left half-space": "half-space",
              "right half-space": "half-space", "center": "center"}
LANE_ORDER = ["left wing", "left half-space", "center", "right half-space", "right wing"]


def _prep(core) -> pd.DataFrame:
    R = core.RUNS
    R = R[~R["set_piece"].fillna(False).astype(bool)].copy() if "set_piece" in R else R.copy()
    lane, _ = loader.zone_index(np.stack([R.x_start.to_numpy(float), R.y_start.to_numpy(float)], 1))
    R["start_lane"] = np.array([lab for _, lab in loader.LANES])[lane]
    R["start_group"] = R.start_lane.map(LANE_GROUP)
    side = R.y_end.abs() - R.y_start.abs()
    R["sideways"] = np.where(side >= SIDE_M, "outward", np.where(side <= -SIDE_M, "inward", "straight"))
    R["shape"] = (np.where(R.kind == "carry", "carry", "off-ball") + " from " + R.start_group + ", "
                  + R.sideways)
    R["seconds"] = (R.frame_end - R.frame_start) / core.FPS
    R["pulls"] = R.n_dragged.fillna(0) > 0
    R["space"] = R.created_opp_half.fillna(0).clip(lower=0)
    R["creates"] = R.space > 0
    R["negative"] = R.created.fillna(0) < 0
    R["type"] = R.run_type.fillna("other").str.replace("_", " ")
    return R


def _lane_share(rows: pd.DataFrame) -> pd.Series:
    cols = {"sp_" + k: lab for k, lab in loader.LANES}
    s = rows[list(cols)].rename(columns=cols).sum()[LANE_ORDER]
    return s / s.sum() if s.sum() > 0 else s * np.nan


def _box_share(rows: pd.DataFrame) -> float:
    tot = rows.space.sum()
    return float(rows["sp_penalty_box"].sum() / tot) if tot > 0 and "sp_penalty_box" in rows else np.nan


def _find(core, R, mid, player, clock, frame_start, clk):
    cand = R[(R.match_id == mid) & (R.player_id.map(core.mins["name"]).astype(str).str.strip().str.lower()
                                    == str(player).strip().lower())]
    if str(frame_start).strip() not in ("", "nan"):
        cand = cand[cand.frame_start == int(float(frame_start))]
        return cand.index[0] if len(cand) else None
    try:
        mm, ss = map(int, str(clock).strip().split()[-1].split(":"))
    except ValueError:
        return None
    if not len(cand):
        return None
    want = mm * 60 + ss
    secs = cand.frame_start.map(lambda f: sum(int(a) * b for a, b in zip(clk(mid, f).split(":"), (60, 1))))
    gap = (secs - want).abs()
    gap = gap[gap <= TOL_S]
    return gap.idxmin() if len(gap) else None


def _pct(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.0%}"


def showcase_context(core, showcase: Path | None = None, out_dir: Path | None = None):
    """Context for every showcase play. Returns (table, markdown) and writes both to data/outputs/zones/."""
    root = Path(core.ROOT) if hasattr(core, "ROOT") else Path(core.OUT_DIR).parents[1]
    showcase = showcase or root / "app" / "showcase.csv"
    out_dir = Path(out_dir or Path(core.OUT_DIR) / "zones")
    out_dir.mkdir(parents=True, exist_ok=True)
    R = _prep(core)
    S = pd.read_csv(showcase, comment="#", dtype=str).fillna("")
    clk = review.event_clock(core)
    min_minutes = 20 if getattr(core, "QUICK", False) else MIN_MINUTES

    PA = core.players_all.copy()
    PA["player_id"] = pd.to_numeric(PA.player_id, errors="coerce").astype("Int64")
    R["player_id"] = pd.to_numeric(R.player_id, errors="coerce").astype("Int64")
    pmin = PA.groupby("player_id").minutes_tip.sum()
    pmin.index = pmin.index.astype("int64")
    tip = PA.groupby(["match_id", "team_id"]).minutes_tip.max().groupby("team_id").sum()
    otip = PA.groupby(["match_id", "team_id"]).minutes_otip.max().groupby("team_id").sum()
    opp = {}
    for m, meta in core.metas.items():
        opp[(m, meta.home_id)], opp[(m, meta.away_id)] = meta.away_id, meta.home_id
    R["def_team"] = [opp.get((m, t)) for m, t in zip(R.match_id, R.team_id)]

    # league baselines
    L_pull, L_create = R.pulls.mean(), R.creates.mean()
    L_lane = _lane_share(R)
    L_box = _box_share(R)
    sp = R.groupby("player_id").space.sum()
    sp.index = sp.index.astype("int64")
    per30 = sp / pmin.reindex(sp.index).to_numpy() * PER_MIN
    ranked = per30[pmin.reindex(per30.index).to_numpy() >= min_minutes].sort_values(ascending=False)
    if not len(ranked):
        print(f"WARNING: no player has {min_minutes} minutes with the ball ({pmin.notna().sum()} players with "
              f"minutes, most {pmin.max():.0f}); ranks are left out")
    lanes_cols = ["sp_" + k for k, _ in loader.LANES] + ["sp_" + k for k, _ in loader.DEPTHS]
    zone_lab = {"sp_" + k: lab for k, lab in loader.LANES + loader.DEPTHS}
    league_zone = R[lanes_cols].sum()
    att_idx = (R.groupby("team_id")[lanes_cols].sum().div(tip, axis=0)
               / (league_zone / tip.sum())).rename(columns=zone_lab)
    def_idx = (R.groupby("def_team")[lanes_cols].sum().div(otip, axis=0)
               / (league_zone / otip.sum())).rename(columns=zone_lab)

    rows, md = [], ["# Showcase plays as tendencies", "",
                    f"League baseline: {len(R):,} movements (set-piece restarts left out); {L_pull:.0%} pull a "
                    f"defender, {L_create:.0%} create space; space opens "
                    + ", ".join(f"{k} {v:.0%}" for k, v in L_lane.items()) + f"; {L_box:.0%} of it in the penalty box.",
                    ""]
    neg = R[R.pulls]
    md += [f"Of movements that pull a defender, {neg.negative.mean():.0%} have a negative net by xThreat value "
           "(they open space but close more valuable space elsewhere)."]
    P = getattr(core, "PASSES", None)
    if P is not None and len(P) and {"into_created_space", "sk_line_break"} <= set(P.columns):
        a = P[P.into_created_space.fillna(False).astype(bool)].sk_line_break.fillna(False).astype(bool).mean()
        b = P[~P.into_created_space.fillna(False).astype(bool)].sk_line_break.fillna(False).astype(bool).mean()
        if np.isfinite(a) and np.isfinite(b):
            md += [f"Passes into created space break a line {a:.0%} of the time, other passes {b:.0%}."]
    md += [""]

    for s in S.itertuples():
        try:
            mid = int(s.match_id)
        except ValueError:
            continue
        i = _find(core, R, mid, s.player, s.clock, getattr(s, "frame_start", ""), clk)
        if i is None:
            md += [f"## {s.player} {s.clock} ({mid})", "", "Not found in the loaded movements (set-piece restart, "
                   "or the clock is more than 3 s off).", ""]
            continue
        r = R.loc[i]
        pid, team = int(r.player_id), r.team_id
        tname, oname = core.team_names.get(team, team), core.team_names.get(r.def_team, r.def_team)
        same = R[R["shape"] == r["shape"]]
        same_type = R[R.type == r.type]
        mine = R[R.player_id == pid]
        mine_type = mine[mine.type == r.type]
        mine_shape = mine[mine["shape"] == r["shape"]]
        team_rows = R[R.team_id == team]
        lane_s = _lane_share(same)
        p30 = per30.get(pid, np.nan)
        rank = (list(ranked.index).index(pid) + 1) if pid in ranked.index else None
        zone = r.get("space_lane", "") or ""
        depth = r.get("space_depth", "") or ""
        a_z = att_idx.loc[team, zone] if zone and team in att_idx.index else np.nan
        d_z = def_idx.loc[r.def_team, zone] if zone and r.def_team in def_idx.index else np.nan
        a_d = att_idx.loc[team, depth] if depth and team in att_idx.index else np.nan
        d_d = def_idx.loc[r.def_team, depth] if depth and r.def_team in def_idx.index else np.nan
        my_lane = _lane_share(mine)
        row = dict(match_id=mid, player=s.player, clock=s.clock, note=getattr(s, "note", ""), team=tname,
                   opponent=oname, kind=r.kind, type=r.type, shape=r["shape"], seconds=round(float(r.seconds), 1),
                   pulled=int(r.n_dragged or 0), net=round(float(r.created or 0), 4),
                   space_zone=f"{zone}, {depth}".strip(", "),
                   shape_n=len(same), shape_pulls=same.pulls.mean(), shape_creates=same.creates.mean(),
                   shape_center=lane_s.get("center"), shape_box=_box_share(same),
                   shape_negative=same[same.pulls].negative.mean() if same.pulls.any() else np.nan,
                   type_creates=same_type.creates.mean(),
                   long_pct=(R.seconds < r.seconds).mean(), long_creates=R[R.seconds >= LONG_S].creates.mean(),
                   player_n=len(mine), player_pulls=mine.pulls.mean(), player_creates=mine.creates.mean(),
                   player_type_n=len(mine_type), player_type_creates=mine_type.creates.mean() if len(mine_type) else np.nan,
                   player_shape_share=len(mine_shape) / max(len(mine), 1), league_shape_share=len(same) / len(R),
                   player_negative=mine[mine.pulls].negative.mean() if mine.pulls.any() else np.nan,
                   player_per30=p30, player_rank=rank, players_ranked=len(ranked),
                   player_minutes=float(pmin.get(pid, np.nan)),
                   player_center=my_lane.get("center"), player_box=_box_share(mine),
                   team_zone_index=a_z, opp_zone_index=d_z, team_depth_index=a_d, opp_depth_index=d_d,
                   team_type_share=(team_rows[team_rows.type == r.type].space.sum() / max(team_rows.space.sum(), 1e-9)),
                   league_type_share=same_type.space.sum() / max(R.space.sum(), 1e-9))
        rows.append(row)
        q = row
        md += [f"## {s.player} · {tname} v {oname} · {s.clock}", "",
               f"*{q['note']}*\n" if q["note"] else "",
               f"**The play.** {q['type'] if 'carry' in q['type'] else r.kind.replace('_', '-') + ' (' + q['type'] + ')'}, {q['shape']}, {q['seconds']} s; "
               f"pulled {q['pulled']} defender(s); net {q['net']:+.3f}; space opened in the {q['space_zone'] or 'own half'}.",
               "",
               f"- **The pattern** ({q['shape']}, {q['shape_n']:,} movements in the league): pulls a defender "
               f"{_pct(q['shape_pulls'])} (league {_pct(L_pull)}), creates space {_pct(q['shape_creates'])} "
               f"(league {_pct(L_create)}); {_pct(q['shape_center'])} of its space opens in the center (league "
               f"{_pct(L_lane.get('center'))}), {_pct(q['shape_box'])} in the box (league {_pct(L_box)}); "
               f"{_pct(q['shape_negative'])} of its pulls have a negative net.",
               f"- **The movement type** ({q['type']}): creates space {_pct(q['type_creates'])}; "
               f"{_pct(q['league_type_share'])} of all space in the league, {_pct(q['team_type_share'])} of "
               f"{tname}'s.",
               f"- **The player** ({q['player_n']} movements): pulls {_pct(q['player_pulls'])}, creates space "
               f"{_pct(q['player_creates'])}; "
               + (f"{q['player_per30']:.3f} space per 30 min with the ball, rank {q['player_rank']} of "
                  f"{q['players_ranked']} with {min_minutes}+ minutes; " if q["player_rank"] else
                  f"{q['player_minutes']:.0f} minutes with the ball, too few to rank; ")
               + f"{_pct(q['player_shape_share'])} of his movements are this shape (league {_pct(q['league_shape_share'])}); "
               f"his {q['type']} movements create space {_pct(q['player_type_creates'])} ({q['player_type_n']}); "
               f"{_pct(q['player_center'])} of his space opens in the center, {_pct(q['player_box'])} in the box; "
               f"{_pct(q['player_negative'])} of his pulls have a negative net.",
               (f"- **The teams**: {tname} create space in the {zone} at {q['team_zone_index']:.2f}× the league "
                f"rate and in the {depth} at {q['team_depth_index']:.2f}×; {oname} concede there at "
                f"{q['opp_zone_index']:.2f}× and {q['opp_depth_index']:.2f}×." if zone and depth else
                "- **The teams**: no space in the opponent's half on this play, so no zone to compare."),
               f"- **Length**: longer than {_pct(q['long_pct'])} of movements; movements of {LONG_S:.0f} s or "
               f"more create space {_pct(q['long_creates'])}.",
               ""]
    T = pd.DataFrame(rows)
    text = "\n".join(line for line in md)
    (out_dir / "showcase_context.md").write_text(text, encoding="utf-8")
    T.to_csv(out_dir / "showcase_context.csv", index=False, encoding="utf-8")
    return T, text
