"""Figures for the write-up.

space_maps: where each team opens space in the opponent's half (or where each defense concedes it), drawn on
half-pitches. A large league map shows where space opens overall; one small map per team shows where that team's space
opens compared with the league (more in orange, less in purple), with its volume against the league average.
player_maps: the same for individual players (the README figure): the league map, then one map per player for the
players who draw the most space per 30 minutes with the ball, each compared with the league.

    from spacecreation import loader, figures
    core = loader.init(ROOT)
    figures.space_maps(core, path="figures/zones/space_map_teams.png")                  # attacking teams
    figures.space_maps(core, mode="concede", path="figures/zones/space_map_defenses.png")
    figures.player_maps(core, path="figures/zones/space_map_players.png", top=12, min_minutes=90)
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Arc, Rectangle
from scipy.ndimage import gaussian_filter, zoom

INK, MUTED, LINE, SURFACE = "#1f2a24", "#5f6b64", "#c9cfcb", "#ffffff"
PITCH = "#f4f6f4"
# Sequential (league map): one hue, light to dark. Diverging (teams): purple <-> orange around a gray midpoint, so
# it never reads as the dashboard's red (home) / blue (away).
SEQ = LinearSegmentedColormap.from_list("space_seq", ["#f4f6f4", "#cde8e4", "#8fcac1", "#3f9e93", "#17675f", "#0b3f3a"])
DIV = LinearSegmentedColormap.from_list("space_div", ["#4b2a7f", "#8c6bb8", "#c9bedf", "#efefef",
                                                      "#f6c48f", "#e5832e", "#9a4708"])
LANE_NAMES = ["right wing", "right half-space", "center", "left half-space", "left wing"]


def _half_pitch(ax, length=105.0, width=68.0):
    """A vertical half-pitch, attack going up. Horizontal axis = -y (the attacker's right is on the right)."""
    h, w = length / 2, width / 2
    kw = dict(color=LINE, lw=0.9, zorder=3)
    ax.plot([-w, w, w, -w, -w], [0, 0, h, h, 0], **kw)                      # touchlines, halfway, goal line
    ax.add_patch(Rectangle((-20.16, h - 16.5), 40.32, 16.5, fill=False, ec=LINE, lw=0.9, zorder=3))  # box
    ax.add_patch(Rectangle((-9.16, h - 5.5), 18.32, 5.5, fill=False, ec=LINE, lw=0.9, zorder=3))     # six-yard box
    ax.add_patch(Arc((0, h - 11), 18.3, 18.3, theta1=217, theta2=323, color=LINE, lw=0.9, zorder=3))  # D
    ax.add_patch(Arc((0, 0), 18.3, 18.3, theta1=0, theta2=180, color=LINE, lw=0.9, zorder=3))         # center circle
    ax.plot([-3.66, 3.66], [h, h], color=MUTED, lw=2.2, zorder=4, solid_capstyle="butt")               # goal
    ax.set_xlim(-w - 1, w + 1)
    ax.set_ylim(-1, h + 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


def _zone_guides(ax, length=105.0, width=68.0):
    """Faint dashed lane edges and the final-third line, matching the zone labels used elsewhere."""
    h = length / 2
    for e in (-20.16, -9.16, 9.16, 20.16):
        ax.plot([e, e], [0, h], color=MUTED, lw=0.6, ls=(0, (2, 3)), alpha=0.45, zorder=3)
    ax.plot([-width / 2, width / 2], [h - length / 3] * 2, color=MUTED, lw=0.6, ls=(0, (2, 3)), alpha=0.45, zorder=3)


def _grid(core, maps):
    """Sum coarse maps (rows = movements) into the opponent's half as an image (rows = depth from halfway up to the
    goal, columns = the attacker's right to left on screen... flipped so his right is on the right)."""
    G = core.COARSE
    pts = G.points
    tot = np.clip(np.asarray(maps, float), 0, None).sum(0) if len(maps) else np.zeros(len(pts))
    xs, ys = np.unique(pts[:, 0]), np.unique(pts[:, 1])
    img = np.zeros((len(xs), len(ys)))
    ix, iy = np.searchsorted(xs, pts[:, 0]), np.searchsorted(ys, pts[:, 1])
    img[ix, iy] = tot
    keep = xs > core.HALF_X
    img, xs = img[keep], xs[keep]
    img = img[:, ::-1]                    # horizontal = -y
    return img, xs, -ys[::-1]


def _fit_texts(fig, items, min_size=5.5, gap_px=6):
    """Shrink each caption (and, as a last resort, shorten it with an ellipsis) until it is no wider than its map
    plus the gap to the next one, so captions never run into each other whatever font the machine has."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for t, ax in items:
        room = ax.get_window_extent(r).width + gap_px
        while t.get_window_extent(r).width > room and t.get_fontsize() > min_size:
            t.set_fontsize(t.get_fontsize() - 0.5)
        s = t.get_text()
        while t.get_window_extent(r).width > room and len(s) > 4:
            s = s[:-2]
            t.set_text(s.rstrip(" ·") + "…")


def _smooth(img, sigma=0.9, up=6):
    return np.clip(zoom(gaussian_filter(img, sigma, mode="nearest"), up, order=3), 0, None)


def _extent(xs, ys):
    dx, dy = np.diff(xs).mean(), np.diff(ys).mean()
    return [ys[0] - dy / 2, ys[-1] + dy / 2, xs[0] - dx / 2, xs[-1] + dx / 2]   # [left, right, bottom, top]


def _lane_shares(core, runs):
    from . import loader
    cols = ["sp_" + k for k, _ in loader.LANES]
    s = runs[cols].sum()
    s = s / s.sum() if s.sum() > 0 else s
    return {lab: float(s["sp_" + k]) for k, lab in loader.LANES}


def space_maps(core, runs=None, mode: str = "create", path: str | Path | None = None, per_min: float = 30.0,
               min_minutes: float = 0.0, title: str | None = None, subtitle: str | None = None,
               credit: str = "Analytics Cup 2.0 · SkillCorner A-League 2024/25 tracking", dpi: int = 200):
    """Draw the league map and one map per team. mode "create": by attacking team, per 30 minutes with the ball.
    mode "concede": by defending team, per 30 minutes without it. Returns (fig, table of per-team numbers)."""
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Inter", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]}):
        return _space_maps(core, runs, mode, path, per_min, min_minutes, title, subtitle, credit, dpi)


def player_maps(core, runs=None, path: str | Path | None = None, top: int = 12, min_minutes: float = 90.0,
                players=None, per_min: float = 30.0, title: str | None = None, subtitle: str | None = None,
                credit: str = "Analytics Cup 2.0 · SkillCorner A-League 2024/25 tracking", dpi: int = 200):
    """Draw the league map and one map per player: the `top` players by space drawn per 30 minutes with the ball,
    among players with at least `min_minutes` with the ball (or the player ids in `players`, in that order). Volume
    is against the average player. Returns (fig, table of per-player numbers, every eligible player)."""
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Inter", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]}):
        return _space_maps(core, runs, "create", path, per_min, min_minutes, title, subtitle, credit, dpi,
                           by="player", top=top, players=players)


def _space_maps(core, runs, mode, path, per_min, min_minutes, title, subtitle, credit, dpi, by="team", top=None,
                players=None):
    import pandas as pd
    from . import loader

    R = core.RUNS if runs is None else runs
    if "set_piece" in R:
        R = R[~R["set_piece"].astype(bool)]
    R = loader.space_zones(R.copy())
    R = R[R.defence_map.notna() & (R.created_opp_half.fillna(0) > 0)]
    PA = core.players_all
    if mode == "concede":
        opp = {}
        for m, meta in core.metas.items():
            opp[(m, meta.home_id)], opp[(m, meta.away_id)] = meta.away_id, meta.home_id
        key = pd.Series([opp.get((m, t)) for m, t in zip(R.match_id, R.team_id)], index=R.index)
        minutes = PA.groupby(["match_id", "team_id"]).minutes_otip.max().groupby("team_id").sum()
        verb, unit = "concede", "without the ball"
    else:
        key = R.team_id
        minutes = PA.groupby(["match_id", "team_id"]).minutes_tip.max().groupby("team_id").sum()
        verb, unit = "create", "with the ball"
    names = core.team_names

    league_img, xs, ys = _grid(core, np.stack(R.defence_map.values) if len(R) else [])
    league_rate = league_img / minutes.sum() * per_min        # per team: the big map is always the league's
    L = _smooth(league_rate)
    L_share = _smooth(league_img / max(league_img.sum(), 1e-12))
    if by == "player":
        M = core.mins
        key = R.player_id
        minutes = M.minutes_tip.astype(float)
        # every player's minutes with the ball, so the average player is the right yardstick (not just the ones who
        # created space)
        league_total = league_img.sum() / max(minutes.sum(), 1e-12) * per_min
    else:
        league_total = league_rate.sum()

    teams = []
    for t, g in R.groupby(key):
        if t is None or pd.isna(t) or (minutes.get(t, 0) <= min_minutes and not (players is not None and t in players)):
            continue
        img, _, _ = _grid(core, np.stack(g.defence_map.values))
        rate = img / minutes[t] * per_min
        share = _smooth(img / max(img.sum(), 1e-12))
        lanes = _lane_shares(core, g)
        d = dict(team_id=t, team=names.get(t, str(t)), volume=rate.sum() / league_total, diff=share - L_share,
                 n=len(g), matches=int(g.match_id.nunique()), minutes=float(minutes[t]),
                 **{f"share_{k}": v for k, v in lanes.items()})
        if by == "player":
            d.update(player_id=t, player=str(M["name"].get(t, t)), team=str(M["team"].get(t, "")),
                     position=str(M["role"].get(t, "")), team_id=M["team_id"].get(t),
                     pulls=int(g.n_dragged.fillna(0).gt(0).sum()) if "n_dragged" in g else len(g),
                     per30=float(rate.sum()))
            del d["team_id"]
        teams.append(d)
    teams.sort(key=lambda d: -d["volume"])
    every = teams
    if players is not None:
        order = {p: i for i, p in enumerate(players)}
        teams = sorted([d for d in teams if d.get("player_id", d.get("team_id")) in order],
                       key=lambda d: order[d.get("player_id", d.get("team_id"))])
    elif top:
        teams = teams[:top]
    league_lanes = _lane_shares(core, R)

    # ---- layout: league map on the left, small multiples on the right
    n = max(len(teams), 1)
    # as close to square as fits, at most 3 rows: 4 teams -> 2x2, 6 -> 3x2, 12 -> 4x3, 13 -> 5x3
    nrows = min(3, math.ceil(math.sqrt(n)))
    ncols = math.ceil(n / nrows)
    fig = plt.figure(figsize=(16, 9), facecolor=SURFACE)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.95], left=0.025, right=0.985, top=0.80, bottom=0.03,
                             wspace=0.06)
    axL = fig.add_subplot(outer[0])
    axL.set_anchor("N")
    right = outer[1].subgridspec(nrows, ncols, hspace=0.42, wspace=0.07)

    ext = _extent(xs, ys)
    ext[2] = 0.0                          # the first row of cells starts at the halfway line
    _half_pitch(axL)
    axL.add_patch(Rectangle((-34, 0), 68, 52.5, color=PITCH, zorder=0))
    im = axL.imshow(L, origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=np.percentile(L, 99.5) or 1,
                    interpolation="bilinear", zorder=1)
    _zone_guides(axL)
    groups = {"wide": league_lanes["left wing"] + league_lanes["right wing"],
              "half-spaces": league_lanes["left half-space"] + league_lanes["right half-space"],
              "center": league_lanes["center"]}
    axL.set_title("The league", loc="left", fontsize=15, fontweight="bold", color=INK, pad=24)
    axL.text(0, 1.012, f"Center {groups['center']:.0%}  ·  half-spaces {groups['half-spaces']:.0%}  ·  "
                       f"wide {groups['wide']:.0%} of space {verb}d", transform=axL.transAxes, fontsize=10,
             color=MUTED, va="bottom")
    cax = axL.inset_axes([0.08, -0.06, 0.84, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    vmax = im.get_clim()[1]
    cb.set_ticks([0, vmax], labels=["none", "most"])
    cb.ax.tick_params(labelsize=8, colors=MUTED, length=0)
    cb.set_label(f"Space {verb}d per {per_min:.0f} min {unit} (xThreat-weighted)", fontsize=9, color=MUTED)
    axL.annotate("", xy=(37.5, 46), xytext=(37.5, 30), annotation_clip=False,
                 arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    axL.text(38.6, 38, "attack", rotation=90, fontsize=8, color=MUTED, va="center", ha="left")

    # one shared scale for every team map, set by the typical team rather than the most extreme one, so a team with
    # very few matches (whose map swings hardest) saturates instead of washing out everyone else's colors
    peaks = [np.percentile(np.abs(d["diff"]), 99.5) for d in teams]
    lim = float(min(max(peaks), 1.5 * np.median(peaks))) if peaks else 1e-9
    lim = max(lim, 1e-9)
    norm = TwoSlopeNorm(0, -lim, lim)
    fit = []                                  # captions shrunk afterwards if they're wider than their map
    for k, d in enumerate(teams):
        ax = fig.add_subplot(right[k // ncols, k % ncols])
        _half_pitch(ax)
        ax.add_patch(Rectangle((-34, 0), 68, 52.5, color=PITCH, zorder=0))
        imd = ax.imshow(d["diff"], origin="lower", extent=ext, cmap=DIV, norm=norm, interpolation="bilinear",
                        zorder=1)
        _zone_guides(ax)
        # the team's biggest lean against the league, by lane
        lean = max(LANE_NAMES, key=lambda z: d[f"share_{z}"] - league_lanes[z])
        games = f"{d['matches']} match{'es' if d['matches'] != 1 else ''}"
        if by == "player":
            ax.set_title(d["player"], loc="left", fontsize=11, fontweight="bold", color=INK, pad=27)
            lines = ((f"{d['team']}  ·  {d['position']}  ·  {games}", 14),
                     (f"{d['volume']:.1f}× average player  ·  leans {lean}", 3))
        else:
            ax.set_title(d["team"], loc="left", fontsize=11, fontweight="bold", color=INK, pad=27)
            lines = ((f"{d['volume']:.1f}× league volume  ·  {games}", 14), (f"leans {lean}", 3))
        # offsets in points, so the two caption lines keep their spacing whatever size the maps are drawn at
        for txt, up in lines:
            fit.append((ax.annotate(txt, xy=(0, 1), xycoords="axes fraction", xytext=(0, up),
                                    textcoords="offset points", fontsize=8, color=MUTED, va="bottom",
                                    annotation_clip=False), ax))
        fit.append((ax._left_title, ax))
    if teams:
        cax2 = axL.inset_axes([0.08, -0.25, 0.84, 0.022])   # under the league map, so the team maps get the height
        cb2 = fig.colorbar(imd, cax=cax2, orientation="horizontal")
        cb2.outline.set_visible(False)
        cb2.set_ticks([-lim, 0, lim], labels=["less than the league", "league", "more than the league"])
        cb2.ax.tick_params(labelsize=8, colors=MUTED, length=0)
        whose = "Player maps: where each player's" if by == "player" else "Team maps: where each team's"
        cax2.set_title(f"{whose} space opens, compared with the league", fontsize=9, color=MUTED, pad=6)

    if by == "player":
        who = "players pull defenses open"
        order_note = (f"The {len(teams)} players who draw the most space per {per_min:.0f} min with the ball "
                      f"(at least {min_minutes:.0f} min)." if players is None else "")
    else:
        who = "defenses concede" if mode == "concede" else "teams pull defenses open"
        order_note = "Teams ordered by volume."
    fig.text(0.025, 0.955, title or f"Where A-League {who}", fontsize=22, fontweight="bold", color=INK, va="top")
    if by == "player":     # one line: a second would run into the panel titles
        sub = subtitle or (f"Value-weighted space created in the opponent's half, {R.match_id.nunique()} matches. "
                           f"{order_note} Attack goes up.")
    else:
        sub = subtitle or (f"Value-weighted space {verb}d in the opponent's half by attacking movements, "
                           f"{R.match_id.nunique()} matches. Attack goes up; dashed lines mark the lanes and the final "
                           f"third. {order_note}")
    fig.text(0.025, 0.905, sub, fontsize=11, color=MUTED, va="top")
    fig.text(0.025, 0.02, credit, fontsize=8, color=MUTED)
    _fit_texts(fig, fit)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    table = pd.DataFrame([{k: v for k, v in d.items() if k != "diff"} for d in teams])
    if by == "player":
        return fig, table, pd.DataFrame([{k: v for k, v in d.items() if k != "diff"} for d in every])
    return fig, table
