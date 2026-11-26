"""Space Creation Explorer, passer-view edition.

The same dashboard as app/dashboard.py, plus two panels under the main pitch that follow the play frame by frame:

  * Passer view: the player on the ball, with a contour map of where a pass would be worth most. Three layers:
      - value (contour lines): threat of the spot x can the ball get there x does his team control it
      - threat (purple shading): how much more dangerous the spot is than where the ball is now (xThreat surface)
      - feasibility (white fade): spots the ball can't safely reach are faded out
  * Runner view: the green-star player from the main view (the teammate best placed to use the space), with the same
    map around him, his arrow to the best spot, and what that spot is worth.

Both panels can be centred on their player (the pitch slides around him) or show the full pitch.

Run from the project folder:
    python app/dashboard_passer.py                  # then open http://127.0.0.1:8050
    python app/dashboard_passer.py --port 8060
    python app/dashboard_passer.py --check-feasibility   # how well feasibility separates completed passes, then exit

Feasibility is physics-based (first version): a ground pass travels at BALL_SPEED_MS and is cut out if any defender
can reach a point on its path before the ball gets there (same arrival-time model as the beneficiary code: reaction
time, then top speed). A lofted pass (only for passes of LOFT_MIN_M or more) can only be cut out near where it lands.
The settings below are first guesses, to be checked with --check-feasibility and the validation scorecard.
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import dashboard as base  # noqa: E402  (loads the data and builds the main dashboard)
from dashboard import ClientsideFunction, CTX, Input, Output, core, dcc, enc, html, np  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Settings (feasibility of a pass)
# ---------------------------------------------------------------------------------------------------------------------
BALL_SPEED_MS = 15.0     # average speed of a ground pass
LOFT_SPEED_MS = 18.0     # average speed of a lofted pass along the ground distance
LOFT_MIN_M = 20.0        # lofted passes are only considered from this distance
LOFT_LAND_FRAC = 0.8     # a lofted pass can only be cut out over the last 20% of its path
PASS_RELEASE_S = 0.2     # time to play the pass
PATH_SAMPLES = 12        # points checked along each pass
PATH_CLEAR_M = 1.0       # ignore the first metre (the ball is at the passer's feet)
MAX_PASS_M = 60.0        # beyond this a pass is treated as not on
INTERCEPT_SIGMA = core.ARRIVAL_SIGMA   # seconds: how sharply "just in time" turns into "too late"
HOLD_PASSER_S = 3.0      # keep showing the last passer this long while the ball travels (nobody on the ball)

pparser = argparse.ArgumentParser()
pparser.add_argument("--check-feasibility", action="store_true")
pargs, _ = pparser.parse_known_args()


def feasibility(c, st, origin):
    """Chance a pass from `origin` reaches each grid cell before a defender cuts it out (0-1, one value per cell)."""
    pts = c.grid.points
    D = pts - origin
    dist = np.linalg.norm(D, axis=1)
    s = np.linspace(0, 1, PATH_SAMPLES + 1)[1:]
    P = origin + s[:, None, None] * D[None]                       # (K, N, 2) points along every pass
    dk = s[:, None] * dist[None]                                  # distance the ball has travelled at each point
    dxy, dv = st["pos"][st["dfn"]], st["vel"][st["dfn"]]
    keep = ~np.isnan(dxy[:, 0])
    if not keep.any():
        return np.ones(len(pts))
    t_def = core.arrival_times(dxy[keep], dv[keep], P.reshape(-1, 2)).min(0).reshape(dk.shape)

    def safe(speed, mask):
        margin = np.where(mask, t_def - (PASS_RELEASE_S + dk / speed), np.inf).min(0)
        return 1.0 / (1.0 + np.exp(-np.clip(margin, -50, 50) / INTERCEPT_SIGMA))

    ground = safe(BALL_SPEED_MS, dk >= PATH_CLEAR_M)
    lofted = np.where(dist >= LOFT_MIN_M, safe(LOFT_SPEED_MS, s[:, None] >= LOFT_LAND_FRAC), 0.0)
    feas = np.maximum(ground, lofted)
    feas[dist > MAX_PASS_M] = 0.0
    return feas


@lru_cache(maxsize=8)
def possession_windows(mid):
    """SkillCorner player_possession windows for a match: arrays of frame_start, frame_end, player_id, team_id."""
    ev = core.events_all
    pp = ev[(ev.event_type == "player_possession") & (ev.match_id == mid)].dropna(
        subset=["frame_start", "frame_end", "player_id", "team_id"]).sort_values("frame_start")
    return (pp.frame_start.to_numpy(int), pp.frame_end.to_numpy(int), pp.player_id.to_numpy(int),
            pp.team_id.to_numpy(int))


def on_ball(mid, frame):
    """(player_id, team_id) of whoever SkillCorner has on the ball at this frame, or (None, None)."""
    f0, f1, pid, tid = possession_windows(mid)
    k = np.searchsorted(f0, frame, side="right") - 1
    if k >= 0 and f1[k] >= frame:
        return int(pid[k]), int(tid[k])
    return None, None


def add_views(data):
    """Add the passer per frame and his feasibility map to a precomputed play (any kind: play, team play, free)."""
    mid, team, idxs = int(data["key"]["match"]), int(data["key"]["team"]), data["key"]["frames"]
    c = CTX.get(mid)
    trk = c.trk
    col = {int(p): j for j, p in enumerate(trk.player_ids)}
    vg = np.asarray(c.value_grid, float)
    data["vgrid"] = enc(vg, vg.max())
    last, last_i = None, None
    for f, i in zip(data["frames"], idxs):
        pid, tid = on_ball(mid, int(trk.frames[i]))
        holding = False
        if pid is not None and tid != team:
            last = None                                   # the other team has it: no passer
        elif pid is not None:
            last, last_i = pid, i
        elif last is not None and (i - last_i) <= HOLD_PASSER_S * core.FPS:
            holding = True                                # ball travelling: keep the last passer
        else:
            last = None
        f["psr"] = None
        if last is None or last not in col:
            continue
        st = core.frame_state(trk, i, team)
        origin = st["pos"][col[last]]
        if np.isnan(origin[0]):
            continue
        f["psr"] = [last, round(float(origin[0]), 2), round(float(origin[1]), 2), holding]
        f["feas"] = enc(feasibility(c, st, origin))
    return data


# every way a play is loaded goes through these, so wrap them (the main dashboard looks them up by name)
for _fn in ("precompute_play", "precompute_teamplay", "precompute_free"):
    setattr(base, _fn, (lambda orig: (lambda *a, **k: add_views(orig(*a, **k))))(getattr(base, _fn)))


# ---------------------------------------------------------------------------------------------------------------------
# Check: does feasibility separate completed from failed passes?
# ---------------------------------------------------------------------------------------------------------------------
def check_feasibility():
    from sklearn.metrics import roc_auc_score
    P = core.PASSES
    P = P[P.match_id.isin(core.RUNS.match_id.unique())].dropna(subset=["target_x", "target_y", "completed"])
    rows = []
    for mid, g in P.groupby("match_id"):
        c = CTX.get(int(mid))
        trk = c.trk
        col = {int(p): j for j, p in enumerate(trk.player_ids)}
        for r in g.itertuples():
            i = int(trk.idx(int(r.frame_pass)))
            st = core.frame_state(trk, i, int(r.team_id))
            j = col.get(int(r.player_id))
            origin = st["pos"][j] if j is not None and not np.isnan(st["pos"][j, 0]) else st["ball"]
            cell = c.grid.cell(np.array([r.target_x, r.target_y]))[0]
            rows.append((bool(r.completed), float(feasibility(c, st, origin)[cell]), r.high_pass is True,
                         float(np.hypot(r.target_x - origin[0], r.target_y - origin[1]))))
    import pandas as pd
    R = pd.DataFrame(rows, columns=["completed", "feas", "high", "dist"])
    print(f"{len(R):,} passes in {P.match_id.nunique()} scored matches; {R.completed.mean():.0%} completed")
    if R.completed.nunique() == 2:
        print(f"AUC of feasibility for completion: {roc_auc_score(R.completed, R.feas):.3f} (0.5 = no better than chance)")
    R["band"] = pd.cut(R.feas, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0])
    print(R.groupby("band", observed=True).agg(passes=("completed", "size"), completed=("completed", "mean")).round(2))
    print(R.groupby("high").agg(passes=("completed", "size"), feas=("feas", "mean"), completed=("completed", "mean"))
          .rename(index={True: "lofted (SkillCorner)", False: "ground / unknown"}).round(2))


# ---------------------------------------------------------------------------------------------------------------------
# Layout: the two new panels go right under the timeline
# ---------------------------------------------------------------------------------------------------------------------
VIEW_LAYERS = [("value", "Pass value (contours)"), ("threat", "Threat (shading)"), ("feas", "Fade what the ball can't reach")]
GRAPH_CFG = dict(displaylogo=False, scrollZoom=False, displayModeBar=False)

views = html.Div(className="views", children=[
    html.Div(className="views-head", children=[
        dcc.RadioItems([{"label": "Centred on the player", "value": "centre"}, {"label": "Full pitch", "value": "full"}],
                       "centre", id="view-frame", className="pills", inline=True),
        dcc.Checklist([{"label": n, "value": k} for k, n in VIEW_LAYERS], [k for k, _ in VIEW_LAYERS], id="view-layers",
                      className="pills", inline=True),
    ]),
    html.Div(className="views-row", children=[
        html.Div(className="view", children=[
            html.Div(id="passer-title", className="view-title", children="Passer view"),
            dcc.Graph(id="passer-pitch", className="view-pitch", config=GRAPH_CFG),
            dcc.Markdown(id="passer-read", className="view-read"),
        ]),
        html.Div(className="view", children=[
            html.Div(id="runner-title", className="view-title", children="Runner view"),
            dcc.Graph(id="runner-pitch", className="view-pitch", config=GRAPH_CFG),
            dcc.Markdown(id="runner-read", className="view-read"),
        ]),
    ]),
    html.P("Value = threat of the spot × chance the ball gets there × your team's control there. Contours are drawn "
           "at the same levels in every frame, so peaks rise and fall as players move.", className="hint"),
])


def insert_after(node, target_id, new):
    """Put `new` right after the component with id `target_id` in the layout tree."""
    kids = getattr(node, "children", None)
    if kids is None or isinstance(kids, (str, int, float)):
        return False
    if not isinstance(kids, list):
        if getattr(kids, "id", None) == target_id:
            node.children = [kids, new]
            return True
        return insert_after(kids, target_id, new)
    for k, ch in enumerate(kids):
        if getattr(ch, "id", None) == target_id:
            kids.insert(k + 1, new)
            return True
        if insert_after(ch, target_id, new):
            return True
    return False


assert insert_after(base.app.layout, "frame", views), "couldn't find the timeline to put the new panels under"
base.app.title = "Space Creation Explorer: passer view"

base.app.clientside_callback(ClientsideFunction("passer", "views"),
                             Output("passer-pitch", "figure"), Output("passer-title", "children"),
                             Output("passer-read", "children"), Output("runner-pitch", "figure"),
                             Output("runner-title", "children"), Output("runner-read", "children"),
                             Input("playdata", "data"), Input("frame", "value"), Input("view-frame", "value"),
                             Input("view-layers", "value"))
app = base.app

if __name__ == "__main__":
    if pargs.check_feasibility:
        check_feasibility()
    else:
        app.run(debug=base.args.debug, port=base.args.port)
