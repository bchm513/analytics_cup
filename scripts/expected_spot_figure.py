"""The expected-spot idea drawn from real data, for one pulled defender at one moment.

For the defender a showcase movement pulled, at the end of that movement, this draws:
- every moment in the OTHER matches (as the model was fitted: leave-one-out) where a defender with the same team,
  role and phase stood while the ball was nearby, placed relative to his team's block as it is now, shaded by how
  much weight the model gives it (ball distance, Gaussian kernel, bandwidth CF_BANDWIDTH);
- the expected spot the model gives (the hollow ring), his real position, the attacker, the ball, and everyone else.

When his own team has too little nearby data (as the model's fallback chain does), it uses all teams' defenders in the
same role and phase, and says so on the figure.

    python scripts/expected_spot_figure.py --match 1925299 --player "N. Acosta" --clock 90:10

Writes docs/img/expected_spot_<player>_<clock>.png (1920x1080, for the video slide). Takes a few minutes: it reads
the tracking of every other match.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spacecreation import loader, review  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RED, BLUE, INK, MUTED, TURF, LINE = "#c8394e", "#1d6aa8", "#1f2a24", "#4f5c55", "#eef3ec", "#c9d3c6"
MAX_DOTS = 400


def find_movement(core, mid, player, clock):
    R = core.RUNS
    names = R.player_id.map(core.mins["name"]).astype(str).str.strip().str.lower()
    cand = R[(R.match_id == mid) & (names == player.strip().lower()) & (R.n_dragged.fillna(0) > 0)]
    if not len(cand):
        sys.exit(f"No movement by {player} in {mid} that pulled a defender")
    clk = review.event_clock(core)
    mm, ss = map(int, clock.split(":"))
    want = mm * 60 + ss
    secs = cand.frame_start.map(lambda f: sum(int(a) * b for a, b in zip(clk(mid, f).split(":"), (60, 1))))
    gap = (secs - want).abs()
    if gap.min() > 3:
        sys.exit(f"No pulling movement by {player} within 3 s of {clock} (nearest {gap.min():.0f} s off)")
    return cand.loc[gap.idxmin()]


def samples(core, mids, team, role, pg, ball_now):
    """Offsets from the block centre, and kernel weights, for defenders of `team` (None = any team) in `role`."""
    offs, ws = [], []
    for m in mids:
        meta = core.metas[m]
        if team is not None and team not in (meta.home_id, meta.away_id):
            continue
        trk, meta = core.load_match(m)
        roles = dict(zip(meta.players.player_id, meta.players.role))
        idx = np.flatnonzero((trk.poss_team != -1) & ~np.isnan(trk.ball[:, 0]))[::core.TRAIN_STRIDE]
        for i in idx:
            if core.phase_group(trk.phase[i]) != pg:
                continue
            st = core.frame_state(trk, i)
            d2 = ((st["ball"] - ball_now) ** 2).sum()
            w = np.exp(-d2 / (2 * core.CF_BANDWIDTH ** 2))
            if w < 0.02:
                continue
            group = st["dfn"]
            outfield = np.array([roles.get(trk.player_ids[j]) != "GK" for j in group])
            centers = core.block_centre_others(st["pos"], group, outfield)
            for k, j in enumerate(group):
                if roles.get(trk.player_ids[j]) != role or (team is not None and trk.team_ids[j] != team):
                    continue
                if np.isnan(centers[k, 0]) or np.isnan(st["pos"][j, 0]):
                    continue
                offs.append(st["pos"][j] - centers[k])
                ws.append(w)
        print(f"  {m}: {len(ws)} samples so far")
    return np.array(offs).reshape(-1, 2), np.array(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", type=int, required=True)
    ap.add_argument("--player", required=True, help="the attacker whose movement pulled the defender")
    ap.add_argument("--clock", required=True, help="mm:ss, as the dashboard shows it")
    a = ap.parse_args()

    core = loader.init(ROOT)
    mv = find_movement(core, a.match, a.player, a.clock)
    pid_def = int(list(mv.dragged_ids)[0])
    ctx = core.build_ctx(a.match)
    trk = ctx.trk
    i = int(np.searchsorted(trk.frames, mv.frame_end))
    st = core.frame_state(trk, i, team=mv.team_id)
    col = {p: j for j, p in enumerate(trk.player_ids)}
    j_def, j_att = col[pid_def], col[int(mv.player_id)]
    pos, ball = st["pos"], st["ball"]
    team_def = int(trk.team_ids[j_def])
    roles = dict(zip(ctx.meta.players.player_id, ctx.meta.players.role))
    role = roles.get(pid_def, "OTHER")
    pg = core.phase_group(trk.phase[i])
    expected = ctx.expected([j_def], "out", ball, trk.phase[i], pos)[0]

    # the defender's block centre now (outfield teammates, without him)
    on = ~np.isnan(pos[:, 0])
    out_mask = np.array([roles.get(p) != "GK" for p in trk.player_ids])
    mates = np.flatnonzero(on & (trk.team_ids == team_def) & out_mask & (np.arange(len(on)) != j_def))
    centre = pos[mates].mean(0)

    others = [m for m in core.match_ids if m != a.match]
    print(f"Defender {core.mins['name'].get(pid_def, pid_def)} ({role}), phase {pg}: reading {len(others)} matches")
    offs, ws = samples(core, others, team_def, role, pg, ball)
    scope = f"{core.team_names.get(team_def, team_def)} {role}s"
    if ws.sum() < core.CF_MIN_NEFF / core.TRAIN_STRIDE:
        print("Too little data for his own team; using every team's defenders in this role, as the model does")
        offs, ws = samples(core, others, None, role, pg, ball)
        scope = f"all teams' {role}s"
    order = np.argsort(-ws)[:MAX_DOTS]
    dots, wd = centre + offs[order], ws[order] / ws.max()

    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(TURF)
    core.draw_pitch(ax, ctx.meta.pitch_length, ctx.meta.pitch_width, color=LINE)
    ax.scatter(dots[:, 0], dots[:, 1], s=60, c=BLUE, alpha=np.clip(0.08 + 0.5 * wd, 0, 1), lw=0, zorder=2)
    for k in st["att"]:
        if k != j_att and on[k]:
            ax.scatter(*pos[k], s=110, c=RED, alpha=0.35, lw=0, zorder=3)
    for k in st["dfn"]:
        if k != j_def and on[k]:
            ax.scatter(*pos[k], s=110, c=BLUE, alpha=0.35, lw=0, zorder=3)
    ax.plot([expected[0], pos[j_def, 0]], [expected[1], pos[j_def, 1]], ls="--", c=BLUE, lw=2, zorder=4)
    ax.scatter(*expected, s=900, facecolors="none", edgecolors=BLUE, lw=4, zorder=5)
    ax.scatter(*pos[j_def], s=320, c=BLUE, zorder=6)
    ax.scatter(*pos[j_att], s=320, c=RED, zorder=6)
    ax.scatter(*ball, s=120, c="white", edgecolors=INK, lw=2.5, zorder=7)
    lab = dict(fontsize=20, zorder=8)
    ax.annotate("Expected spot", expected, xytext=(-22, 22), textcoords="offset points", color=BLUE, weight="bold", ha="right", **lab)
    ax.annotate(f"{core.mins['name'].get(pid_def, 'Defender')} now", pos[j_def], xytext=(14, -26),
                textcoords="offset points", color=BLUE, **lab)
    ax.annotate(a.player, pos[j_att], xytext=(14, -26), textcoords="offset points", color=RED, **lab)
    ax.text(0.01, 0.01, f"Dots: where {scope} stood in {len(ws):,} similar moments from {len(others)} other matches, "
            f"shaded by the model's weight (ball distance). {a.player} · {a.clock}",
            transform=ax.transAxes, fontsize=16, color=MUTED, zorder=8)
    plt.subplots_adjust(0.01, 0.02, 0.99, 0.99)
    out = ROOT / "docs" / "img" / f"expected_spot_{re.sub(r'[^a-z0-9]+', '_', a.player.lower()).strip('_')}_{a.clock.replace(':', '')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=TURF)
    gap = float(np.linalg.norm(pos[j_def] - expected))
    print(f"Saved {out.relative_to(ROOT)}  ({len(ws):,} moments, {scope}; defender {gap:.1f} m from his expected spot)")


if __name__ == "__main__":
    main()
