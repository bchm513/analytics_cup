"""Space Creation Explorer — interactive dashboard.

Run from the project folder (after running the notebook through Section 12 once):
    python app/dashboard.py              # opens http://127.0.0.1:8050 (a loading page until the dashboard is up;
                                         # loading can take about a minute)
    python app/dashboard.py --port 8060 --root path/to/analytics-cup-football

How it stays fast: when you pick a play, the server computes every frame once (a few seconds) and sends the whole play
to the browser. Playing, pausing, scrubbing, switching layers and selecting players then run in the browser
(assets/space.js) with no round trip per frame. Clicking an attacker fetches his "where can I get to first" map for the
whole play in one request.
"""
from __future__ import annotations

import argparse
import time
import os
import sys
from functools import lru_cache
from pathlib import Path

T_START = time.time()            # for the "loaded in" line in the log (first page request)
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

parser = argparse.ArgumentParser()
parser.add_argument("--root", default=str(ROOT))
parser.add_argument("--port", type=int, default=8050)
parser.add_argument("--debug", action="store_true")
parser.add_argument("--quick", action="store_true", help="show the quick-mode results (the two pose matches)")
parser.add_argument("--no-browser", action="store_true", help="don't open the loading page in the browser")
parser.add_argument("--no-splash", action="store_true", help="no loading page while the matches load")
args, _ = parser.parse_known_args()

# A light loading page on the dashboard's port within a second of starting, while everything below loads; it turns
# into the dashboard by itself (app/splash_server.py). Not in the debug reloader's child process (the parent has it).
SPLASH = None
if __name__ == "__main__" and not args.no_splash and os.environ.get("WERKZEUG_RUN_MAIN") is None:
    sys.path.insert(0, str(APP_DIR))
    import splash_server  # noqa: E402
    SPLASH = splash_server.start(args.port, open_browser=not args.no_browser)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dash import ALL, ClientsideFunction, Dash, Input, Output, State, dash_table, dcc, html, no_update  # noqa: E402
from dash import ctx as dash_ctx  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from spacecreation import loader  # noqa: E402
from spacecreation import review  # noqa: E402

if args.quick:
    os.environ["SPACECREATION_QUICK"] = "1"
core = loader.init(args.root)
CTX = loader.ContextCache(size=3)
# one match's tracking is built at a time: the showcase preloading (below) and a click must not build the same match
# twice side by side
import threading  # noqa: E402
_CTX_LOCK, _ctx_get = threading.RLock(), CTX.get


def _ctx_get_locked(mid):
    with _CTX_LOCK:
        return _ctx_get(mid)


CTX.get = _ctx_get_locked
PLAYS: dict = {}


# ---------------------------------------------------------------------------------------------------------------------
# Known examples to verify against: SkillCorner's own labels (always available) and, once 02_validation.ipynb
# has run, the next-pass test, passing-option check and blind-review verdicts
# (data/outputs/validation_runs.pkl).
# ---------------------------------------------------------------------------------------------------------------------
def load_verify():
    R = core.RUNS
    ev = core.events_all
    sk = ev[ev.event_type == "off_ball_run"][["match_id", "event_id", "event_subtype", "dangerous", "xthreat",
                                               "push_defensive_line", "break_defensive_line", "x_start", "y_start",
                                               "x_end", "y_end", "frame_start", "frame_end"]].copy()
    sk["sk_event_id"] = sk.event_id.astype(str)
    sk = sk.drop(columns="event_id").drop_duplicates(["match_id", "sk_event_id"])
    left = R[["match_id"]].assign(sk_event_id=R.sk_event_id.astype(str)).reset_index()
    m = left.merge(sk, on=["match_id", "sk_event_id"], how="left").set_index("index").reindex(R.index)
    V = pd.DataFrame(index=R.index)
    V["sk"] = R.sk_event_id.notna() & m.event_subtype.notna()
    V["sk_subtype"] = m.event_subtype
    V["sk_dangerous"] = m.dangerous.eq(True)
    V["sk_push"] = m.push_defensive_line.eq(True)
    V["sk_break"] = m.break_defensive_line.eq(True)
    V["sk_xthreat"] = m.xthreat
    for c in ("x_start", "y_start", "x_end", "y_end", "frame_start", "frame_end"):
        V[f"sk_{c}"] = m[c]
    path = core.OUT_DIR / "validation_runs.pkl"
    if not path.exists():
        return V, False
    vr = pd.read_pickle(path)
    keys = ["match_id", "player_id", "frame_start", "kind"]
    extra = [c for c in vr.columns if c not in keys and c not in V.columns and not c.startswith("sk_")]
    j = (R[keys].reset_index().merge(vr[keys + extra].drop_duplicates(keys), on=keys, how="left")
         .set_index("index").reindex(R.index))
    for c in extra:
        V[c] = j[c]
    return V, True


VERIFY, HAS_VALIDATION = load_verify()


def _yes(s):
    return s.astype(str).str.strip().str.lower().str[0].eq("y")


def _no(s):
    return s.astype(str).str.strip().str.lower().str[0].eq("n")


def verify_mask(key):
    V = VERIFY
    col = lambda c: V[c] if c in V else pd.Series(np.nan, index=V.index)
    if key == "sk":
        return V.sk
    if key == "not_sk":                           # off-ball movements SkillCorner doesn't tag
        return (core.RUNS.kind == "off_ball").reindex(V.index, fill_value=False) & ~V.sk
    if key == "sk_dangerous":
        return V.sk_dangerous
    if key == "sk_line":
        return V.sk_push | V.sk_break
    if key == "hit":
        return col("has_pass").eq(True) & col("hit_top1").eq(True)
    if key == "miss":
        return col("has_pass").eq(True) & col("ben_id").notna() & ~col("hit_top1").eq(True)
    if key == "option":
        return col("ben_is_option").eq(True)
    if key == "showcase":
        return pd.Series(V.index.isin(SHOWCASE), index=V.index)
    if key == "review":
        return col("review_case_id").notna()
    if key == "review_bad":
        # any "no" on the checks of the model (current checklist and the older one), or a defender it missed
        return (_no(col("review_run_real")) | _no(col("review_pull_real")) | _no(col("review_movement_real"))
                | _no(col("review_dragged_correct")) | _no(col("review_beneficiary_correct"))
                | _yes(col("review_missed_defender")))
    return pd.Series(True, index=V.index)


VERIFY_OPTS = [("sk", "Matched to a SkillCorner run", False),
               ("not_sk", "Not a SkillCorner run (most space first)", False),
               ("sk_dangerous", "SkillCorner: dangerous run", False),
               ("sk_line", "SkillCorner: pushed or broke the defensive line", False),
               ("hit", "Next pass reached the predicted runner", True),
               ("miss", "Next pass went to someone else", True),
               ("option", "Predicted runner was a SkillCorner passing option", True),
               ("review", "In a review set", True),
               ("review_bad", "Review disagreed with the model", True)]
QUICK = bool(getattr(core, "QUICK", False))


# ---------------------------------------------------------------------------------------------------------------------
# Showcase plays (app/showcase.csv): the list the dashboard opens on in quick mode, in the file's order. One row per
# movement: match_id, player (as shown in the list), clock (mm:ss, the movement's start as shown in the list),
# optional frame_start (exact; otherwise the clock is matched within SHOWCASE_TOL_S), and a note for yourself.
# ---------------------------------------------------------------------------------------------------------------------
SHOWCASE_FILE = APP_DIR / "showcase.csv"
SHOWCASE_TOL_S = 3


def load_showcase():
    """RUNS indices of the showcase plays, in the file's order (rows that match nothing are reported and skipped)."""
    if not SHOWCASE_FILE.exists():
        return []
    try:
        S = pd.read_csv(SHOWCASE_FILE, comment="#", dtype=str).fillna("")
    except Exception as exc:
        print(f"WARNING: couldn't read {SHOWCASE_FILE.name}: {exc!r}")
        return []
    R, out = core.RUNS, []
    for row in S.itertuples():
        try:
            mid = int(row.match_id)
        except (TypeError, ValueError):
            continue
        cand = R[(R.match_id == mid) & (R.player_id.map(name).str.strip().str.lower()
                                        == str(row.player).strip().lower())]
        if getattr(row, "frame_start", "") not in ("", None):
            cand = cand[cand.frame_start == int(float(row.frame_start))]
        elif len(cand) and str(row.clock).strip():
            try:
                mm, ss = map(int, str(row.clock).strip().split()[-1].split(":"))
                p = 1 if mm < 45 else 2
                secs = (cand.frame_start - period_starts(mid)[p]) / core.FPS + (45 * 60 if p == 2 else 0)
                gap = (secs - (mm * 60 + ss)).abs()
                cand = cand[(cand.period == p) & (gap <= SHOWCASE_TOL_S)]
                cand = cand.loc[[gap[cand.index].idxmin()]] if len(cand) else cand
            except Exception:
                cand = cand.iloc[0:0]
        if len(cand):
            out.append(int(cand.index[0]))
        elif mid in set(R.match_id):              # only matches loaded in this run are checked
            print(f"Showcase: no movement found for {row.player} at {row.clock} in match {mid}")
    return list(dict.fromkeys(out))


SHOWCASE: list = []        # filled once the helpers below exist (see START_VERIFY)


def check_tags(idx):
    """Short tags for the list: SK = SkillCorner run, ★ dangerous, L = pushed/broke the line, ✓/✗ next pass, R = reviewed."""
    if idx not in VERIFY.index:
        return ""
    v = VERIFY.loc[idx]
    t = []
    if v.sk:
        t.append("SK" + ("★" if v.sk_dangerous else ""))
    if v.sk_push or v.sk_break:
        t.append("L")
    if v.get("has_pass") is True or v.get("has_pass") == 1:
        if pd.notna(v.get("ben_id")):
            t.append("✓" if v.get("hit_top1") in (True, 1) else "✗")
    if pd.notna(v.get("review_case_id", np.nan)):
        t.append("R")
    return " ".join(t)


def _plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def _x(t):
    import html as _h
    return _h.escape(str(t))


def play_summary(c, trk, run, team, kind, a, peak, ov, vac, pinfo, timing):
    """The 'This play' panel as a compact table (HTML): who and what, the space numbers (opened, covered, net, usable),
    when and where it peaks, the vacated spot and the ball, then the checks against known examples."""
    def num(v):
        return "–" if v is None or pd.isna(v) else f"{v:.3f}"
    gross, lost = getattr(run, "created_gross", np.nan), getattr(run, "created_lost", np.nan)
    net = float(run.created)
    rows = [("Space opened", f"<b>{num(gross)}</b> xT·m²"),
            ("Space covered", f"{num(lost)} xT·m²"),
            ("Net", f"<b class='{'neg' if net < 0 else ''}'>{net:.3f}</b> xT·m²"
                    + (f" · {run.created_opp_half:.3f} in the opponent's half" if net > 0 else ""))]
    if pd.notna(getattr(run, "usable_space", np.nan)):
        rows.append(("Usable", f"{run.usable_space:.3f} xT·m² ({run.usable_share:.1%} of the net)"))
    where = where_at_peak(c, (ov["scenes"].get(peak) or core.run_scene(c, run, peak, with_created=True))["created"])
    rows.append(("Peak", core.match_clock(trk, peak) + (" · " + where.replace(", centered in the ", "")
                                                        .replace("**", "") if where else "")))
    rows.append(("Prime window", f"{core.match_clock(trk, ov['w0'])} to {core.match_clock(trk, ov['w1'])}"
                 if ov["pmax"] > 0 else "none (designed and real space never overlap)"))
    if vac.get("spot") is not None:
        verdict = {"clear": "Clear", "overload": "Overloaded: more attackers than defenders can get there",
                   "covered": "Covered: defenders still hold it"}[vac["cover"]]
        rows.append(("Vacated spot", f"{verdict}<br><span class='muted'>{_plural(vac['defenders_near'], 'defender')} "
                                     f"within {core.COVER_R:.0f} m · {_plural(vac['attackers_near'], 'teammate')} "
                                     f"within {core.COVER_T:.1f} s</span>"))
    else:
        rows.append(("Vacated spot", "none"))
    if pinfo:
        rows.append(("Ball played", f"{core.match_clock(trk, pinfo['idx'])} · {_x(name(pinfo['passer']))} → "
                                    f"{_x(name(pinfo['receiver']))}<br><span class='muted'>{timing}, "
                                    f"{'completed' if pinfo['completed'] else 'not completed'}</span>"))
    else:
        rows.append(("Ball played", "no pass in this window"))
    out = [f"<div class='ps-who'><b>{_x(name(run.player_id))}</b> · {_x(core.team_names.get(team, ''))}</div>",
           f"<div class='ps-what'>{_x(kind)} · {core.match_clock(trk, a)}</div>",
           "<table class='ps'>" + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows) + "</table>"]
    if net < 0:
        out.append("<p class='ps-note'>The net is negative <b>by xThreat value</b>: where the pulled defenders ended "
                   "up covers ground with a higher xThreat than the spots they left (usually pulled back toward their "
                   "own goal), so the pull cost the attack more <b>xThreat-weighted</b> space than it opened, even if "
                   "it opened more square meters. The contours show the space it did open.</p>")
    checks = [l for l in verify_lines(run)[2:] if l]
    if checks:
        out.append("<div class='ps-h'>Checks against known examples</div><ul class='ps-checks'>"
                   + "".join(f"<li>{_x(l)}</li>" for l in checks) + "</ul>")
    return "".join(out)


def verify_lines(run):
    """Checks against known examples for one movement, for the 'This play' panel."""
    idx = int(run.Index)
    if idx not in VERIFY.index:
        return []
    v = VERIFY.loc[idx]
    out = ["", "**Checks against known examples**"]
    if v.sk:
        flags = [f for f, ok in (("pushed the defensive line", v.sk_push), ("broke the defensive line", v.sk_break)) if ok]
        out.append(f"SkillCorner: {str(v.sk_subtype).replace('_', ' ')} run"
                   + (", dangerous" if v.sk_dangerous else "")
                   + (f", xThreat {v.sk_xthreat:.3f}" if pd.notna(v.sk_xthreat) else "")
                   + ("; " + " and ".join(flags) if flags else ""))
    elif run.kind == "off_ball":
        out.append("SkillCorner: not tagged as a run")
    if not HAS_VALIDATION:
        if not getattr(core, "QUICK", False):     # the quick run never has them: no instruction it can't follow
            out.append("Next-pass and review checks: run notebooks/02_validation.ipynb")
        return out
    if v.get("has_pass") in (True, 1) and pd.notna(v.get("receiver")):
        rec = name(int(v.receiver))
        if pd.notna(v.get("ben_id")):
            ok = v.get("hit_top1") in (True, 1)
            out.append(f"Next pass went to {rec}; the model's predicted runner was {name(int(v.ben_id))} "
                       f"{'✓' if ok else '✗'}")
            out.append("Predicted runner was " + ("" if v.get("ben_is_option") in (True, 1) else "not ")
                       + "a SkillCorner passing option")
        else:
            out.append(f"Next pass went to {rec}; no usable space for a prediction at that moment")
    elif run.n_dragged > 0:
        out.append(f"No pass within {3:g} s of the movement ending")
    if pd.notna(v.get("review_case_id", np.nan)):
        bits = [f"{lab} {str(v.get(c)).strip()[:1] or '?'}" for c, lab in
                (("review_run_real", "real run"), ("review_movement_real", "real run"),
                 ("review_pull_real", "really pulled"), ("review_dragged_correct", "right attacker"),
                 ("review_missed_defender", "missed a defender"), ("review_beneficiary_correct", "suggestion sensible"))
                if pd.notna(v.get(c, np.nan))]
        note = v.get("review_notes", np.nan)
        out.append(f"Review {v.review_case_id}: " + (", ".join(bits) if bits else "not answered yet")
                   + (f" — {note}" if isinstance(note, str) and note.strip() else ""))
    return out


@lru_cache(maxsize=64)
def options_by(mid, team):
    po = core.events_all[(core.events_all.event_type == "passing_option") & (core.events_all.match_id == mid)
                         & (core.events_all.team_id == team)]
    return po[["player_id", "frame_start", "frame_end"]].dropna().astype(int).values


def options_at(mid, team, frame, tol=5):
    """Players SkillCorner tags as a passing option at this frame (within tol frames)."""
    o = options_by(int(mid), int(team))
    if not len(o):
        return []
    m = (o[:, 1] - tol <= frame) & (o[:, 2] + tol >= frame)
    return sorted(set(int(p) for p in o[m, 0]))


def name(pid):
    return str(core.mins["name"].get(pid, pid))


# ---------------------------------------------------------------------------------------------------------------------
# Team colors: in each match the home team is red and the away team blue, everywhere (players, control lines,
# tables, legend), whether attacking or defending. Clubs are shown by a three-letter code in the lists.
# ---------------------------------------------------------------------------------------------------------------------
CLUB_CODES = [  # (name keyword, code); "western sydney" before "sydney"
    ("western sydney", "WSW"), ("western united", "WUN"), ("adelaide", "ADL"), ("auckland", "AUC"),
    ("brisbane", "BRI"), ("central coast", "CCM"), ("macarthur", "MAC"), ("melbourne city", "MCY"),
    ("melbourne victory", "MVC"), ("newcastle", "NEW"), ("perth", "PER"), ("sydney", "SYD"),
    ("wellington", "WEL"),
]
FALLBACK = ("#c8394e", "#2b6a94")


def _rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def text_on(h):
    """Black or white numbers, whichever reads better on this color."""
    r, g, b = _rgb(h) / 255
    return "#1f2a24" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.6 else "#ffffff"


def club_code(team_id):
    name = str(core.team_names.get(int(team_id), ""))
    for key, code in CLUB_CODES:
        if key in name.lower():
            return code
    return name[:3].upper()


@lru_cache(maxsize=None)
def match_colours(mid):
    """{team_id: color} for one match: the home team red, the away team blue, whether attacking or defending."""
    m = core.metas[int(mid)]
    return {int(m.home_id): FALLBACK[0], int(m.away_id): FALLBACK[1]}


def play_colours(mid, team):
    cols = match_colours(mid)
    att = cols.get(int(team), FALLBACK[0])
    dteam = next((t for t in cols if t != int(team)), None)
    dfn = cols.get(dteam, FALLBACK[1])
    return dict(att=att, dfn=dfn, att_text=text_on(att), dfn_text=text_on(dfn),
                att_name=core.team_names.get(int(team), "Attack"), dfn_name=core.team_names.get(dteam, "Defense"))


def team_styles(mid=None, column="team"):
    """Table styles for one match: each team's name and code in its color (red home, blue away)."""
    if mid is None:
        return []
    out = []
    for t, c in match_colours(mid).items():
        for n in {core.team_names.get(t, ""), club_code(t)}:
            out.append({"if": {"filter_query": f'{{{column}}} = "{n}"', "column_id": column}, "color": c,
                        "fontWeight": 600})
    return out


def match_label(mid):
    m = core.metas[mid]
    return f"{m.team_names[m.home_id]} v {m.team_names[m.away_id]}"


def enc(arr, scale=1.0):
    """0–1 map -> list of ints 0–100 (compact JSON)."""
    return np.clip(np.round(np.nan_to_num(np.asarray(arr, float) / scale) * 100), 0, 100).astype(np.int16).tolist()


def r2(v):
    return [round(float(x), 2) for x in v]


# ---------------------------------------------------------------------------------------------------------------------
# Server-side analysis (once per play)
# ---------------------------------------------------------------------------------------------------------------------
def thresholds():
    """The cutoffs the pass verdicts use, as loaded (the tooltip on a verdict quotes them)."""
    return dict(open_p=float(core.PASS_OPEN_P), played_min=float(core.PLAYED_MIN_P),
                turn_deg=float(core.PASSER_TURN_CONTEST_DEG))


def analyse_play(idx, defender=None):
    """Everything about one movement. With `defender`, only that pulled defender counts: the circles, the line and
    the space are his alone (the blind review grades one runner and one defender at a time)."""
    key = (idx, defender)
    if key in PLAYS:
        return PLAYS[key]
    run = next(core.RUNS.loc[[idx]].itertuples())
    if defender is not None:
        run = run._replace(dragged_ids=[int(defender)])
    c = CTX.get(run.match_id)
    ov = core.overlap_analysis(c, run)
    peak, _ = core.space_peak(c, run)
    vac = core.vacated_check(c, run, peak=peak)
    pinfo = core.pass_info(c, run)
    gmax = max((float(m.max()) for m in ov["real"].values()), default=1e-12) or 1e-12
    gpeak = float(ov["real"][peak].sum()) if peak in ov["real"] else gmax
    play = dict(run=run, ov=ov, peak=peak, vac=vac, pinfo=pinfo, gmax=gmax, gpeak=gpeak, match=int(run.match_id))
    if len(PLAYS) >= 6:
        PLAYS.pop(next(iter(PLAYS)))
    PLAYS[key] = play
    return play


def players_at(c, i, team):
    trk, meta = c.trk, c.meta
    st = core.frame_state(trk, i, team)
    num = dict(zip(meta.players.player_id, meta.players.number))
    out = []
    for cols, side in ((st["att"], "a"), (st["dfn"], "d")):
        for j in cols:
            pid = int(trk.player_ids[j])
            n = num.get(pid)
            out.append([pid, side, round(float(st["pos"][j, 0]), 2), round(float(st["pos"][j, 1]), 2),
                        "" if n is None or n != n else str(int(n)), round(float(np.linalg.norm(st["vel"][j])), 1)])
    return out, st


def stage_text(i, a, e, cut, peak):
    if cut is not None and i > cut:
        return "After the pass: the play continues, nothing is computed"
    s = "Before the movement" if i < a else ("During the movement" if i <= e else "After the movement")
    if a <= i < peak:
        s += f", space peaks in {(peak - i) / core.FPS:.1f} s"
    return s


CONTOUR_LEAD_S = 2.0   # see precompute_play: how far before the start to look for space in short windows


def contour_notice(n_dragged, has_space, has_usable, lead=False, detected=None, team=False, pass_note=None):
    """A note above the pitch saying why a play has no (or only faint) contours, so it isn't mistaken for a bug."""
    what = "team play" if team else "movement"
    notes = []
    if n_dragged <= 0:
        notes.append(f"**No contours:** the model doesn't credit this {what} with pulling a defender out of position, so there is no "
                     "space or suggestion to show.")
    elif not has_space:
        notes.append(f"**No contours:** the model credits {n_dragged} pulled defender{'s' if n_dragged != 1 else ''}, "
                     "but no space opened that a teammate could use.")
    elif not has_usable:
        notes.append("**Faint lines only:** space opened, but no teammate could get there in time, so there is no "
                     "usable-space contour or suggestion.")
    if lead and has_space:
        notes.append("Contours start before the movement because its window is short.")
    if detected is not None and detected == detected and detected < 0.5:
        notes.append(f"Tracking is patchy here: the mover is on camera in {detected:.1%} of frames.")
    if pass_note:
        notes.append(pass_note)
    return " ".join(notes) or None


def pass_notice(trk, e, cut, last):
    """When the clip ends before the team's next pass (review set 11, R24), say so, so a missing pass isn't a bug."""
    if cut is None:
        return "His team doesn't play another pass in the data after this movement, so the clip shows no pass."
    if cut > last:
        return (f"His team's next pass comes {(cut - e) / core.FPS:.1f} s after the movement ends, after the end "
                "of this clip.")
    return None


def precompute_play(idx, defender=None):
    play = analyse_play(idx, defender)
    run, ov, vac, pinfo = play["run"], play["ov"], play["vac"], play["pinfo"]
    c = CTX.get(play["match"])
    trk, g = c.trk, c.grid
    team = int(run.team_id)
    a, e, cut, peak, prime = int(run.idx_start), int(run.idx_end), ov["cut"], play["peak"], int(ov["prime"])
    idxs = [int(i) for i in ov["idxs"]]
    j_run = int(np.flatnonzero(trk.player_ids == run.player_id)[0])
    s_sign = trk.direction.get((team, int(trk.period[a])), 1)
    path = (trk.pos[a:e + 1, j_run] * s_sign).round(2).tolist()

    def build(a_live):
        frames, usable, any_space = [], {}, [False]
        for i in idxs:
            sc = ov["scenes"].get(i) or core.run_scene(c, run, i, with_created=True)
            live = a_live <= i and (cut is None or i <= cut)
            players, st = players_at(c, i, team)
            # ghosts = where each defender would have been, carrying his offset from the movement's start
            exp = core.expected_from_start(c, st["dfn"], i, team, a, st)
            f = dict(i=i, clock=core.match_clock(trk, i), clockf=clock_ff(trk, i), stage=stage_text(i, a, e, cut, peak),
                     poss_ok=bool(core.possession_check(st)),
                     players=players, ball=r2(st["ball"]), runner=r2(sc["runner"]),
                     exp=[[int(trk.player_ids[j]), round(float(x), 2), round(float(y), 2)]
                          for j, (x, y) in zip(st["dfn"], exp) if not np.isnan(x)],
                     pc=enc(sc["pc"]), live=bool(live))
            if live:
                f["created"] = enc(np.clip(sc["created"], 0, None) * c.value_grid, play["gmax"])
                if i in ov["designed"]:
                    f["designed"] = enc(ov["designed"][i], ov["dmax"])
                if i in ov["O"]:
                    f["prime"] = enc(ov["O"][i])
                dragged = set(run.dragged_ids)
                drag_ids = [int(trk.player_ids[k]) for k in st["dfn"] if trk.player_ids[k] in dragged
                            and c.role.get(trk.player_ids[k]) != "GK"]
                # [expected x, y, actual x, y, defender, the mover pulling him]
                f["drag"] = [r2(list(ex) + list(now)) + [pid, *pull_credit(c, run, st, pid, i)]
                             for ex, now, pid in zip(sc["drag_exp"], sc["drag_now"], drag_ids) if not np.isnan(ex[0])]
                gain = np.clip(sc["created"], 0, None) * c.value_grid
                any_space[0] = any_space[0] or gain.sum() > 0
                if i < a:
                    f["stage"] = "Before the movement's start (shown because its window is short)"
                if gain.sum() >= core.LIVE_MIN_FRAC * play["gpeak"]:
                    ben = core.find_beneficiary(c, run, i, sc["created"], **SUGGEST)
                    if ben is not None and ben.get("usable") is not None:
                        usable[i] = ben["usable"]
                    if ben is not None:
                        rk = ben["ranking"]
                        rk = rk[(np.arange(len(rk)) < 5) | (rk.share.to_numpy() >= 0.05)]
                        f["bens"] = [dict(pid=int(r.player_id), name=str(r.name), x0=round(float(sc["P"][int(r.col), 0]), 2),
                                          y0=round(float(sc["P"][int(r.col), 1]), 2), x1=round(float(r.tx), 2),
                                          y1=round(float(r.ty), 2), share=round(float(r.share), 3),
                                          t=round(float(r.time_s), 1), first=round(float(r.ease), 2),
                                          ctrl=round(float(r.control_at_spot), 2), dmin=round(float(r.nearest_def_m), 1),
                                          contested=bool(r.contested), risk=getattr(r, "risk", None) or {})
                                     for r in rk.itertuples()]
                        f["pockets"] = pocket_arrows(ben, lambda k: (float(sc["P"][k, 0]), float(sc["P"][k, 1])))
                        f["pocket_of"], f["pocket_q"] = pocket_layers(c, gain, ben)
                if i >= peak and vac.get("spot") is not None:
                    f["cover"] = [round(float(vac["spot"][0]), 2), round(float(vac["spot"][1]), 2), core.COVER_R, vac["cover"]]
            if cut is not None and i >= cut and pinfo:
                f["pass"] = r2(pinfo["target"])
            f["opts"] = options_at(play["match"], team, int(trk.frames[i]))
            frames.append(f)
        return frames, usable, any_space[0]

    frames, usable, has_space = build(a)
    # contours are required: a credited movement whose own window shows no space (a short window) is drawn from up to
    # CONTOUR_LEAD_S before its start, only for such movements
    lead = False
    if not has_space and int(run.n_dragged) > 0:
        lead = True
        frames, usable, has_space = build(max(idxs[0], a - int(CONTOUR_LEAD_S * core.FPS)))

    umax = max((float(u.max()) for u in usable.values()), default=0.0)     # usable space, scaled to this play's peak
    if umax > 0:
        for f in frames:
            if f["i"] in usable:
                f["usable"] = enc(usable[f["i"]], umax)
    pos = {i: k for k, i in enumerate(idxs)}
    marks = {}
    for key, lab in ((a, "start"), (peak, "peak"), (prime, "prime"), (cut, "pass")):
        if key is not None and key in pos:
            k = pos[key]
            marks[k] = f"{marks[k]} / {lab}" if k in marks else lab
    timing = None
    if pinfo:
        timing = (("early" if pinfo["idx"] < ov["w0"] else ("on time" if pinfo["idx"] <= ov["w1"] else "late"))
                  if ov["pmax"] > 0 else "no prime space")
    kind = "Carry" if run.kind == "carry" else f"Off-ball run ({str(run.run_type).replace('_', ' ')})"
    summary = play_summary(c, trk, run, team, kind, a, peak, ov, vac, pinfo, timing)
    sk_run = None
    if int(run.Index) in VERIFY.index and VERIFY.at[int(run.Index), "sk"]:
        v = VERIFY.loc[int(run.Index)]
        f0 = int(trk.idx(int(v.sk_frame_start)))
        sk_run = dict(x0=float(v.sk_x_start), y0=float(v.sk_y_start), x1=float(v.sk_x_end), y1=float(v.sk_y_end),
                      pos=pos.get(f0, 0) if f0 >= idxs[0] else 0,
                      label=f"SkillCorner: {str(v.sk_subtype).replace('_', ' ')} run")
    return dict(kind="play", thr=thresholds(), sk_run=sk_run, key=dict(match=play["match"], team=team, frames=idxs), title=f"{name(run.player_id)}: {kind}" + (f" (pulling {name(defender)})" if defender is not None else ""),
                grid=dict(xs=r2(g.xs), ys=r2(g.ys), nx=g.nx, ny=g.ny), frames=frames, marks=marks,
                window_end=pos.get(e), start=pos.get(a, 0), runner_path=path, a_pos=pos.get(a, 0), e_pos=pos.get(e, len(idxs) - 1),
                movement="carry" if run.kind == "carry" else "run", runner=int(run.player_id),
                summary=summary, names={str(p): name(p) for p in core.mins.index},
                roles=roles_now(c, idxs[0]),
                notice=contour_notice(int(run.n_dragged), has_space, umax > 0, lead,
                                      float(run.runner_detected) if pd.notna(run.runner_detected) else None,
                                      pass_note=pass_notice(trk, e, cut, idxs[-1])))


@lru_cache(maxsize=None)
def period_starts(mid):
    """First frame of each period, read straight from the cached tracking file (much faster than loading the match)."""
    path = core.CACHE_DIR / f"{mid}_tracking.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        fr, per = z["frames"], z["period"]
    else:
        trk = CTX.get(mid).trk
        fr, per = trk.frames, trk.period
    return {int(p): int(fr[per == p].min()) for p in np.unique(per)}


def clock_of(mid, frame, period):
    """Same match clock as core.match_clock, from a frame number and period."""
    secs = (int(frame) - period_starts(mid)[int(period)]) / core.FPS + (45 * 60 if int(period) == 2 else 0)
    return f"{int(secs // 60):02d}:{int(secs % 60):02d}"


# ---------------------------------------------------------------------------------------------------------------------
# Team plays: every movement by one team in the same moment of play
# ---------------------------------------------------------------------------------------------------------------------
def no_corner_mask(R):
    """Movements during a set-piece restart (corners, free kicks, goal kicks; left out everywhere until possession
    has moved on; the play after still counts)."""
    col = "set_piece" if "set_piece" in R else "corner"
    return R[col].fillna(False).astype(bool) if col in R else pd.Series(False, index=R.index)


@lru_cache(maxsize=32)
def team_plays_for_match(mid):
    R = core.RUNS[(core.RUNS.match_id == mid) & ~no_corner_mask(core.RUNS)]
    Pm = core.PASSES[core.PASSES.match_id == mid] if len(core.PASSES) else core.PASSES
    return core.build_team_plays(R, Pm)


# Suggestions point into the opened space; contested space is still suggested, flagged as contested
SUGGEST = dict(core_frac=core.SUGGEST_CORE_FRAC, free_floor=core.SUGGEST_FREE_FLOOR, pockets=True, offside=True,
               exclude_carrier=True, center_target=True)


ROLE_LOOKBACK_S = 45     # a player's side is read from where he has been over this long before the play
SIDE_SWAP_M = 9.16       # ...switched L/R only when he has been at least this far over on the other side


def roles_now(c, i0):
    """Each player's position as he is playing it now: the match-sheet role, with left and right swapped when he has
    spent the last ROLE_LOOKBACK_S on the other side of the pitch (from his own team's point of view), e.g. a listed
    LW playing on the right reads "RW (listed LW)". Display only."""
    trk = c.trk
    out = {str(p): str(r) for p, r in core.mins["role"].items()}
    w0 = max(int(i0 - ROLE_LOOKBACK_S * core.FPS), int(np.flatnonzero(trk.period == trk.period[i0])[0]))
    if i0 - w0 < core.FPS * 5:
        return out
    for team in (int(c.meta.home_id), int(c.meta.away_id)):
        sign = core.frame_state(trk, i0, team)["sign"]          # his own team's attacking frame: left = +y
        for j in np.flatnonzero(trk.team_ids == team):
            pid = int(trk.player_ids[j])
            role = str(c.role.get(pid, "") or "")
            if len(role) < 2 or role[0] not in "LR" or role == "GK":
                continue
            ys = trk.pos[w0:i0 + 1, j, 1] * sign
            if not np.isfinite(ys).any():
                continue
            y = float(np.nanmean(ys))
            if not np.isfinite(y):
                continue
            side = "L" if y > SIDE_SWAP_M else "R" if y < -SIDE_SWAP_M else None
            if side and side != role[0]:
                out[str(pid)] = f"{side}{role[1:]} (listed {role})"
    return out


def clock_ff(trk, i):
    """Match clock with frames: "61:45:07" (minutes:seconds:frame at 10 frames a second; the clock alone tells
    the half)."""
    p = int(trk.period[i])
    fr = int(trk.frames[i] - trk.frames[trk.period == p].min())
    secs = fr // core.FPS + (45 * 60 if p == 2 else 0)
    return f"{secs // 60:02d}:{secs % 60:02d}:{fr % core.FPS:02d}"


def pull_credit(c, run, st, pid, i):
    """[who pulled him, kind] for one pulled defender in an individual play: the runner, the player on the ball
    (pressing), or nobody (he didn't track back). Display only: the movement's saved score is unchanged."""
    trk = c.trk
    if not core.ATTRIBUTE_PULLS:
        return [int(run.player_id), "pulled"]
    col = {int(trk.player_ids[k]): k for k in list(st["att"]) + list(st["dfn"])}
    car = core.ball_carrier(st, trk)
    car = car if car != int(run.player_id) else None
    who, kind = core.attribute_pull(c, int(run.team_id), col[pid], [col[int(run.player_id)]] if int(run.player_id) in col
                                    else [], int(run.idx_start), i, col.get(car))
    return [who if who is not None else (int(run.player_id) if kind == "pulled" else 0), kind]


def pocket_layers(c, gain, ben):
    """Each separate pocket of opened space with the quality of the best pass into it, so the contours can be drawn
    pocket by pocket (color and fade from the pass's chance, thin dashed lines with little free room) and hovering
    says what each option is worth. Returns (one digit per grid cell: 0 outside, k inside pocket k; per-pocket info)."""
    masks = core.opened_pockets(c, gain)
    if not masks:
        return None, []
    pq = ben.get("pocket_quality") or []
    top = ben["ranking"].iloc[0]
    top_risk = getattr(top, "risk", None) or {}
    cell_of = np.zeros(len(gain), np.int8)
    info = []
    for k, m in enumerate(masks[:9], start=1):
        cell_of[m & (cell_of == 0)] = k
        q = next((x for x in pq if m[x["cell"]]), None)
        if q is None:                                   # fall back to the main suggestion's pass
            q = dict(p=top_risk.get("p_success"), room_m2=top_risk.get("room_m2"), keep=top_risk.get("keep"),
                     tight=bool(top_risk.get("tight")), player_id=int(top.player_id),
                     free_now_m2=top_risk.get("free_now_m2"), rare=bool(top_risk.get("rare")),
                     played=top_risk.get("p_played"))
        info.append(dict(p=q.get("p"), room=q.get("room_m2"), keep=q.get("keep"), tight=bool(q.get("tight")),
                         free_now=q.get("free_now_m2"), pid=q.get("player_id"), rare=bool(q.get("rare")),
                         played=q.get("played"),
                         name=name(q.get("player_id")) if q.get("player_id") is not None else "",
                         share=round(float(gain[m].sum() / max(gain.sum(), 1e-12)), 2)))
    return "".join(map(str, cell_of.tolist())), info


def pocket_arrows(ben, P_of):
    """Extra suggestions: the best runner into each other pocket of opened space (not the main star's pocket)."""
    out = []
    t = ben["target"]
    for pk in ben.get("pockets", []):
        if pk["player_id"] == ben["player_id"] or np.hypot(pk["tx"] - t[0], pk["ty"] - t[1]) < 8:
            continue
        x0, y0 = P_of(pk["col"])
        out.append(dict(pid=pk["player_id"], name=str(pk["name"]), x0=round(x0, 2), y0=round(y0, 2),
                        x1=round(pk["tx"], 2), y1=round(pk["ty"], 2), t=round(pk["time_s"], 1),
                        first=round(pk["ease"], 2), contested=bool(pk["contested"]), risk=pk.get("risk", {}),
                        pocket=round(pk["pocket_share"], 2)))
    return out


def precompute_teamplay(mid, k):
    tp = team_plays_for_match(mid).loc[k]
    c = CTX.get(mid)
    trk, g = c.trk, c.grid
    team = int(tp.team_id)
    i_start, i_end = int(trk.idx(int(tp.frame_start))), int(trk.idx(int(tp.frame_end)))
    same = np.flatnonzero(trk.period == trk.period[i_start])
    lo = int(max(i_start - core.TEAMPLAY_LEAD_S * core.FPS, same[0]))
    hi = int(min(i_end + core.TEAMPLAY_BUFFER_S * core.FPS, same[-1]))
    if tp.pass_frame is not None:                              # the pass, if it's part of the play (core.view_end)
        hi = int(min(core.view_end(trk, hi, i_end, int(trk.idx(int(tp.pass_frame)))), same[-1]))
    lo, hi = core.pad_window(trk, lo, hi, i_start)           # at least MIN_VIEW_S on screen (context only)
    idxs = list(range(lo, hi + 1))
    tpd = dict(team_id=team, match_id=int(mid), members=list(tp.members))
    sign = trk.direction.get((team, int(trk.period[i_start])), 1)

    scenes = {i: core.team_scene(c, tpd, i, with_created=i_start <= i <= i_end) for i in idxs}
    gains = {i: np.clip(sc["created"], 0, None) * c.value_grid for i, sc in scenes.items() if "created" in sc}
    gmax = max((float(v.max()) for v in gains.values()), default=1e-12) or 1e-12
    peak = max(gains, key=lambda i: gains[i].sum()) if gains else i_start
    gpeak = float(gains[peak].sum()) if gains else 0.0

    pass_row = None
    if tp.pass_frame is not None and len(core.PASSES):
        pr = core.PASSES[(core.PASSES.match_id == mid) & (core.PASSES.team_id == team)
                         & (core.PASSES.frame_pass == tp.pass_frame)]
        pass_row = pr.iloc[0] if len(pr) else None
    i_pass = int(trk.idx(int(tp.pass_frame))) if tp.pass_frame is not None else None

    paths = []
    pos = {i: n for n, i in enumerate(idxs)}
    abnormal = [m for m in tp.members if bool(core.RUNS.at[m, "abnormal"])] if "abnormal" in core.RUNS \
        else list(tp.members)
    for m in abnormal:                            # only movements that stand out from the team's own shift
        r = core.RUNS.loc[m]
        a, e = int(r.idx_start), int(r.idx_end)
        j = int(np.flatnonzero(trk.player_ids == r.player_id)[0])
        a_pos = pos.get(a, 0 if a < lo else None)
        if a_pos is None:
            continue
        paths.append(dict(pid=int(r.player_id), kind="carry" if r.kind == "carry" else "run", a_pos=pos.get(a, 0),
                          e_pos=pos.get(min(e, hi), len(idxs) - 1),
                          path=(trk.pos[max(a, lo):min(e, hi) + 1, j] * sign).round(2).tolist()))

    frames, usable = [], {}
    for i in idxs:
        sc = scenes[i]
        live = i_start <= i <= i_end
        players, st = players_at(c, i, team)
        exp = core.expected_from_start(c, st["dfn"], i, team, i_start, st)
        stage = ("Before the play" if i < i_start else ("During the play" if i <= i_end
                 else "After the play: shown for context, nothing is computed"))
        if live and i < peak:
            stage += f", space peaks in {(peak - i) / core.FPS:.1f} s"
        f = dict(i=i, clock=core.match_clock(trk, i), clockf=clock_ff(trk, i), stage=stage, players=players, ball=r2(st["ball"]),
                 poss_ok=bool(core.possession_check(st)),
                 exp=[[int(trk.player_ids[j]), round(float(x), 2), round(float(y), 2)]
                      for j, (x, y) in zip(st["dfn"], exp) if not np.isnan(x)],
                 pc=enc(sc["pc"]), live=bool(live), movers=sorted(sc["movers"]) if live else [])
        if live:
            f["created"] = enc(gains[i], gmax)
            f["drag"] = [r2([ex[0], ex[1], now[0], now[1]]) + [d, m, sc.get("drag_kind", {}).get(d, "pulled")]
                         for d, ex, now, m in sc["drag"]]
            if gains[i].sum() >= core.LIVE_MIN_FRAC * gpeak and gpeak > 0:
                ben = core.team_play_beneficiaries(c, tpd, i, sc["created"], sc["movers"], scene=sc, **SUGGEST)
                if ben is not None and ben.get("usable") is not None:
                    usable[i] = ben["usable"]
                if ben is not None:
                    rk = ben["ranking"]
                    rk = rk[(np.arange(len(rk)) < 5) | (rk.share.to_numpy() >= 0.05)]
                    f["bens"] = [dict(pid=int(r.player_id), name=str(r.name), x0=round(float(sc["P"][int(r.col), 0]), 2),
                                      y0=round(float(sc["P"][int(r.col), 1]), 2), x1=round(float(r.tx), 2),
                                      y1=round(float(r.ty), 2), share=round(float(r.share), 3),
                                      t=round(float(r.time_s), 1), first=round(float(r.ease), 2),
                                      ctrl=round(float(r.control_at_spot), 2), dmin=round(float(r.nearest_def_m), 1),
                                      contested=bool(r.contested), risk=getattr(r, "risk", None) or {})
                                 for r in rk.itertuples()]
                    f["pockets"] = pocket_arrows(ben, lambda k: (float(sc["P"][k, 0]), float(sc["P"][k, 1])))
                    f["pocket_of"], f["pocket_q"] = pocket_layers(c, gains[i], ben)
        if pass_row is not None and i_pass is not None and i >= i_pass:
            f["pass"] = [round(float(pass_row.target_x), 2), round(float(pass_row.target_y), 2)]
        f["opts"] = options_at(mid, team, int(trk.frames[i]))
        frames.append(f)

    umax = max((float(u.max()) for u in usable.values()), default=0.0)     # usable space, scaled to this play's peak
    if umax > 0:
        for f in frames:
            if f["i"] in usable:
                f["usable"] = enc(usable[f["i"]], umax)
    marks = {}
    for key, lab in ((i_start, "start"), (peak, "peak"), (i_pass if i_pass is not None and i_pass <= hi else None,
                                                          "pass")):
        if key is not None and key in pos:
            n = pos[key]
            marks[n] = f"{marks[n]} / {lab}" if n in marks else lab
    counts = {}
    for m in abnormal:                       # one entry per player: "N. Blair (2 runs, 1 carry)"
        pid, kind = int(core.RUNS.at[m, "player_id"]), str(core.RUNS.at[m, "kind"])
        counts.setdefault(pid, {"run": 0, "carry": 0})["carry" if kind == "carry" else "run"] += 1
    movers_txt = ", ".join(
        f"{name(pid)} (" + ", ".join(f"{n} {w}{'s' if n > 1 else ''}" for w, n in c.items() if n) + ")"
        for pid, c in counts.items())
    n_pulled = len({int(d) for m in abnormal for d in core.RUNS.at[m, "dragged_ids"]})
    summary = [f"**{core.team_names.get(team, '')}**, {core.match_clock(trk, i_start)} to {core.match_clock(trk, i_end)}",
               (f"{len(counts)} player{'s' if len(counts) != 1 else ''} moving differently from the team: {movers_txt}"
                if counts else "Nobody moved differently from the team in this play"),
               "",
               f"Defenders pulled out of position: **{n_pulled}**",
               f"Space peaks at {core.match_clock(trk, peak)}" + where_at_peak(c, scenes[peak]["created"]),
               (f"Ball played at {core.match_clock(trk, i_pass)}: {name(int(pass_row.player_id))} to "
                f"{name(int(pass_row.target_id))}, {'completed' if pass_row.completed else 'not completed'}"
                if pass_row is not None else "No pass: the play ends without one"),
               "",
               "Never suggested: a mover for space his own pull opened, the player on the ball, anyone in an offside "
               "position, keepers, and center-backs into the final third."]
    sk_n = int(VERIFY.loc[[m for m in abnormal if m in VERIFY.index], "sk"].sum()) if abnormal else 0
    hits = [m for m in abnormal if verify_mask("hit").get(m, False)]
    summary += ["", "**Checks against known examples**",
                f"{sk_n} of {len(abnormal)} movements matched to a SkillCorner run"]
    if HAS_VALIDATION:
        summary.append(f"Next pass reached a mover's predicted runner: {len(hits)} movement{'s' if len(hits) != 1 else ''}")
    return dict(kind="teamplay", thr=thresholds(), key=dict(match=int(mid), team=team, frames=idxs),
                title=f"{core.team_names.get(team, '')}: team play, {len(abnormal)} movement"
                      f"{'s' if len(abnormal) != 1 else ''}",
                grid=dict(xs=r2(g.xs), ys=r2(g.ys), nx=g.nx, ny=g.ny), frames=frames, marks=marks,
                window_end=pos.get(i_end), start=pos.get(i_start, 0), paths=paths, runner_path=[], a_pos=0, e_pos=0, movement=None, runner=None,
                summary="  \n".join(summary), names={str(p): name(p) for p in core.mins.index},
                roles=roles_now(c, idxs[0]),
                notice=contour_notice(n_pulled, gpeak > 0, umax > 0, team=True))


FREE_BEFORE_S = 10     # "go to a moment": seconds of timeline before the typed clock


def precompute_free(mid, i0):
    c = CTX.get(mid)
    trk, g = c.trk, c.grid
    team = int(trk.poss_team[i0]) if trk.poss_team[i0] != -1 else int(c.meta.home_id)
    same = np.flatnonzero(trk.period == trk.period[i0])
    # the timeline reaches FREE_BEFORE_S back so you can scrub to what led up to it; the play still opens at i0
    idxs = list(range(int(max(i0 - FREE_BEFORE_S * core.FPS, same[0])), int(min(i0 + 200, same[-1])) + 1))
    frames = []
    for i in idxs:
        players, st = players_at(c, i, team)
        pc = core.pitch_control(st["pos"][st["att"]], st["vel"][st["att"]], st["pos"][st["dfn"]],
                                st["vel"][st["dfn"]], st["ball"], g.points)
        exp = c.expected(st["dfn"], "out", st["ball"], trk.phase[i], st["pos"])
        frames.append(dict(i=i, clock=core.match_clock(trk, i), clockf=clock_ff(trk, i), stage="Free exploration", players=players,
                           ball=r2(st["ball"]), pc=enc(pc), live=False,
                           exp=[[int(trk.player_ids[j]), round(float(x), 2), round(float(y), 2)]
                                for j, (x, y) in zip(st["dfn"], exp) if not np.isnan(x)]))
    return dict(kind="free", thr=thresholds(), key=dict(match=int(mid), team=team, frames=idxs),
                title=f"{core.team_names.get(team, '')} in possession, attacking left to right",
                grid=dict(xs=r2(g.xs), ys=r2(g.ys), nx=g.nx, ny=g.ny), frames=frames,
                marks={idxs.index(i0): core.match_clock(trk, i0)} if i0 in idxs else {},
                start=idxs.index(i0) if i0 in idxs else 0, runner_path=[], a_pos=0, e_pos=0, movement=None,
                runner=None, summary=f"Free exploration of {match_label(mid)} from {core.match_clock(trk, i0)}.",
                names={str(p): name(p) for p in core.mins.index},
                roles=roles_now(c, idxs[0]))


def reach_for(key, pid):
    """Where player pid can get before the quickest defender, value-weighted, for every frame of the play."""
    c = CTX.get(key["match"])
    trk = c.trk
    maps, peak = [], 1e-12
    for i in key["frames"]:
        st = core.frame_state(trk, i, key["team"])
        js = [j for j in st["att"] if trk.player_ids[j] == pid]
        if not js:
            maps.append(None)
            continue
        j = js[0]
        t_me = core.arrival_times(st["pos"][[j]], st["vel"][[j]], c.grid.points)[0]
        t_def = core.arrival_times(st["pos"][st["dfn"]], st["vel"][st["dfn"]], c.grid.points).min(0)
        m = 1 / (1 + np.exp(-(t_def - t_me) / core.ARRIVAL_SIGMA)) * c.value_grid
        maps.append(m)
        peak = max(peak, float(m.max()))
    return [None if m is None else enc(m, peak) for m in maps]


# ---------------------------------------------------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------------------------------------------------
def _with_colours(fn):
    def wrapped(*a, **k):
        d = fn(*a, **k)
        d["colors"] = play_colours(d["key"]["match"], d["key"]["team"])
        return d
    return wrapped


precompute_play = _with_colours(precompute_play)
precompute_teamplay = _with_colours(precompute_teamplay)
precompute_free = _with_colours(precompute_free)


# Space zones for the list and its filter (see loader.space_zones)
SHORT_LANE = {"left wing": "L wing", "left half-space": "L half", "center": "Center", "right half-space": "R half",
              "right wing": "R wing"}
SHORT_DEPTH = {"middle third of defense's half": "mid", "final third": "final", "penalty box": "box"}
ZONE_OPTS = [("wide", "Wide (either wing)"), ("left wing", "Left wing"), ("right wing", "Right wing"),
             ("half", "Half-spaces (either)"), ("left half-space", "Left half-space"),
             ("right half-space", "Right half-space"), ("center", "Center"), ("penalty box", "Penalty box"),
             ("final", "Final third (incl. box)"), ("middle third of defense's half", "Middle third of the defense's half")]
ZONE_LANES = {"wide": {"left wing", "right wing"}, "half": {"left half-space", "right half-space"}}


def where_short(lane, depth):
    return f"{SHORT_LANE.get(lane, '')} · {SHORT_DEPTH.get(depth, '')}" if lane else ""


def zone_ok(lane, depth, zone):
    """Does a movement (or team play) whose space mostly opens at lane/depth fall in the chosen zone?"""
    if not zone:
        return True
    if not lane:
        return False
    if zone in ZONE_LANES:
        return lane in ZONE_LANES[zone]
    if zone == "final":
        return depth in ("final third", "penalty box")
    if zone in ("penalty box", "middle third of defense's half"):
        return depth == zone
    return lane == zone


def main_zone(rows):
    """Lane and depth of the center of these movements' combined opened space (each movement's center weighted by
    its space in the opponent's half)."""
    if "space_x" not in rows:
        return "", ""
    w = rows.created_opp_half.fillna(0).to_numpy() * np.isfinite(rows.space_x.to_numpy())
    if w.sum() <= 0:
        return "", ""
    x = float(np.nansum(rows.space_x.to_numpy() * w) / w.sum())
    y = float(np.nansum(rows.space_y.to_numpy() * w) / w.sum())
    lane, depth = loader.zone_of(x, y)
    return str(lane[0]), str(depth[0])


def where_at_peak(c, created):
    lane, depth = peak_zone(created, c.value_grid, c.grid.points)
    return f", centered in the **{lane}, {depth}**" if lane and depth else ""


def peak_zone(created, value_grid, points):
    """Lane and depth of the center of the space opened in the opponent's half at one frame (the play's peak)."""
    m = np.clip(created, 0, None) * value_grid * (points[:, 0] > core.HALF_X)
    if m.sum() <= 0:
        return "", ""
    x, y = (m[:, None] * points).sum(0) / m.sum()
    lane, depth = loader.zone_of(x, y)
    return str(lane[0]), str(depth[0])


LIST_TABLE_STYLE = dict(
    style_table={"width": "100%", "overflowX": "hidden"},
    style_cell={"overflow": "hidden", "textOverflow": "ellipsis", "whiteSpace": "nowrap", "maxWidth": 0,
                "textAlign": "left", "padding": "6px 3px", "fontSize": "13px"},
    css=[{"selector": "table", "rule": "table-layout: fixed; width: 100%;"}],
)
# ---------------------------------------------------------------------------------------------------------------------
app = Dash(__name__, title="Space Creation Explorer", assets_folder=str(APP_DIR / "assets"))
# A start-up screen while the matches load (purely for looks): an attacker runs, a defender is pulled after him and
# the space he leaves opens up. It fades out once the first plays are listed (assets/splash.js).
app.index_string = """<!DOCTYPE html>
<html>
<head>{%metas%}<title>{%title%}</title>
<link rel="icon" type="image/svg+xml" href="/assets/favicon.svg"><link rel="alternate icon" href="/assets/favicon.ico">{%css%}</head>
<body>
<div id="splash" role="status" aria-live="polite">
  <div class="splash-card">
    <svg class="splash-pitch" viewBox="0 0 210 136" aria-hidden="true">
      <rect x="3" y="3" width="204" height="130" rx="2" class="sp-line"/>
      <line x1="105" y1="3" x2="105" y2="133" class="sp-line"/>
      <circle cx="105" cy="68" r="17" class="sp-line"/>
      <rect x="3" y="37" width="32" height="62" class="sp-line"/><rect x="175" y="37" width="32" height="62" class="sp-line"/>
      <ellipse cx="148" cy="62" rx="20" ry="13" class="sp-space"/>
      <ellipse cx="148" cy="62" rx="12" ry="8" class="sp-space sp-space2"/>
      <circle cx="148" cy="62" r="5" class="sp-ghost"/>
      <circle r="5" class="sp-def"/><circle r="5" class="sp-att"/>
    </svg>
    <div class="splash-title">Space Creation Explorer</div>
    <div class="splash-sub">Pulled out of position: how off-ball movement creates space</div>
    <div class="splash-status">Loading the matches&hellip;</div>
  </div>
</div>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""
POSE_GAMES = [1925299, 1996435]          # the two matches with body-pose data: listed first
_scored = set(int(m) for m in core.RUNS.match_id.unique())
_order = [m for m in POSE_GAMES if m in core.match_ids] + [m for m in core.match_ids if m not in POSE_GAMES]
def _match_opt(m):
    """Dropdown entry: the match, then its id in small gray type (search finds either)."""
    text = match_label(m) + (" (pose)" if m in POSE_GAMES else "")
    return {"label": html.Span([text, html.Span(f"  {m}", className="match-id")]), "value": m,
            "search": f"{text} {m}"}


match_opts = [_match_opt(m) for m in _order if m in _scored]
SHOWCASE = load_showcase()
if SHOWCASE:
    VERIFY_OPTS.insert(0, ("showcase", "Showcase plays", False))
# quick mode opens on the showcase list (if there is one), in the match of the first showcase play
# (quick mode without a showcase list: no Verify filter, so the list shows credited pulls, not SkillCorner's runs)
START_VERIFY = "showcase" if (QUICK and SHOWCASE) else (None if QUICK else "sk")
START_MATCH = (int(core.RUNS.match_id[SHOWCASE[0]]) if START_VERIFY == "showcase"
               else (match_opts[0]["value"] if match_opts else None))

PITCH_ITEMS = [("attackers", "Attacking players"), ("defenders", "Defending players"), ("ball", "Ball"),
               ("path", "Path of the movement")]
VERIFY_LAYERS = [("sk_run", "SkillCorner's run (start → end)"), ("sk_options", "SkillCorner's passing options")]
LAYERS = [("links", "Lines from movers to the defenders they pull"), ("pc", "Who controls the pitch"),
          ("bens_all", "Show every suggested run, not just the best"), ("created", "Usable space for teammates"), ("bens", "Where teammates should go"),
          ("drag", "Where pulled defenders would have been (circles)"), ("prime", "Prime space (designed and open)"),
          ("designed", "Designed space (attack only)"), ("cover", "Is the vacated spot covered?"),
          ("expected", "Every defender's expected spot")]
DEFAULT_LAYERS = ["attackers", "defenders", "ball", "path", "links", "pc", "created", "bens", "drag", "cover"]

ABOUT_INTRO = """**What this is for.** Not where open space *is* on the pitch, but where space is **drawn**: how one player's
movement pulls a defender away from where he would have been, and what that opens up for a teammate."""

# (title, text): shown in alphabetical order, each with its own anchor (about-<slug>) so links can jump to it
ABOUT_ITEMS = [
    ("Blind review", """Watch a play with the model hidden, then reveal it and answer. Every question checks the model
for a false positive (it credits a pull, a run or a space that isn't there) or a false negative (it misses a pull);
movements the model didn't credit are drawn too and get only the questions that apply. *Model right* fills a correct
case's answers in one click. A new set never repeats a moment already reviewed with this checklist."""),
    ("Comparing the options", """Each separate pocket of opened space is judged by the best pass into it: its
threat-weighted space x the chance the pass reaches him x the chance the team keeps the ball given the free room there.
The best pocket gets the main suggestion, and within a teammate's area the spot is chosen the same way, so a roomier
space can beat a slightly closer one. Each pocket's contours take the color and fade of its own pass."""),
    ("Lead pass", """When the suggested runner has a long free run toward goal from his spot (at least 10 m, a second
clear of every defender all the way), the star moves ahead of him toward goal (up to 15 m) for him to run onto, and his
details say so. *Gets there before every defender* is a separate number: the runner's own race to the spot."""),
    ("Limitations", """Possession comes from SkillCorner's tags; when a defender is closest to the ball a note appears
and suggestions may be off. Offside is judged from positions at that frame. When several attackers move together, a pull can be credited to the
wrong one, and a pull stays credited after the defender switches to another man. A defender following his man
goal-side can count as pulled even when he is where he should be. Kickoffs are not treated as set pieces. Team-play
totals (full run only) add each mover's space, so two movers pulling the same defender count it twice. Very
occasionally a player isn't tracked correctly (a "ghost" passer, for example); when the broadcast camera cuts to a
close-up, off-screen players can jump. The final review's findings are in `docs/FINAL_REVIEW.md`."""),
    ("Movers", """Players whose movement stands out from their team's shift (black ring). A team play groups one
team's movers in the same moment."""),
    ("Pass-success model", """How likely a pass played into the spot is to reach the receiver: fitted to SkillCorner's
own completion estimates for every passing option in the data, from what the tracking shows (pass length, how close
defenders are to the pass's path and to the spot, the passer's turn, the pressure on the passer, whether the ball or the
runner arrives first, width and xThreat gain), then calibrated to whether real passes reached their man. It ranks real passes almost as well as SkillCorner's
own estimate (AUC 0.865 against 0.896).
Below a 70.0% chance the suggestion is called *contested*; a pass the running passer would have to turn 120° or more
from his run to play is contested too (*against his run*). The arrow and the contours fade from the team's color toward
gray as the chance drops (gray at 45.0% or less), and get fainter when the pass is unlikely; contested ones are dotted
with a hollow star."""),
    ("Played model", """How often players attempt a pass like this: fitted to which of SkillCorner's passing options
was the one actually played, from the same features plus how this option compares with the best of the passer's other
options at that moment (its chance of arriving and its xThreat gain) (AUC 0.634). The pass-success model answers "if he plays it, does it arrive?"; this one
answers "would he play it?". A suggestion attempted less than 20.0% of the time (about half as often as a typical
option) is called *rarely tried*, counts as contested and is drawn like a space with no room to receive: a pass nobody
tries is no more use than one nobody can receive."""),
    ("Positions", """The match-sheet roles, with left and right swapped when a player has been playing on the other
side."""),
    ("Pulled", """A defender moving away from where he would have been, further over time, while nobody covers that
spot, in response to a movement that stands out from his team's own shift (and gets ahead of it, so running with the
play doesn't count). Keepers never count, and there is no space behind the keeper. The line goes to whoever best
explains his movement (moving the same way, staying close): a mover, or the player on the ball when he was drawn to
press it. The line shows only while he is being pulled and goes when the pull stops. No line when he simply didn't track
back or when no mover nearby explains it."""),
    ("Reading a suggestion", """Hover over a star or the space to see the pass in two lines: how often similar passes
reach the runner, and how often similar passes are attempted. Clicking the space selects the best projected runner;
clicking a star, a player or a name in *Where teammates should go at this moment* selects that runner: his arrow
and star show on the pitch, hovering over the space describes his pass, and his row is highlighted (click the name
again to go back). The table gives each runner's numbers: share of the usable space, time to reach, first, control,
pass reaches (pass-success model), pass attempted (played model), free room, possession held and the pass verdict.
Selecting is for a paused play: pressing Play goes back to the best runner at every frame."""),
    ("Room to receive", """A suggestion is also contested when there is no free room next to the spot to receive the
ball (*little free room*). The room is the runner's own: the part of the opened space beside the spot that the attack
controls with no defender within 3 m, each square meter counted by his chance of getting there before any defender, so
a runner who is farther away has less of it. Fitted from 300 real passes into opened space: with under 10 m² of room
the team kept the ball 38.0% of the time, with more about 74.1%; under 4 m² counts as little free room. When the space around the spot is free of defenders now but they would get there before the runner, it says
*long run onto it* instead. Either way the space is drawn with very thin dashed lines."""),
    ("Set pieces", """Corners, free kicks and goal kicks (not throw-ins) are left out from the moment the ball goes dead
until the third real touch (the restart and two more), and for at most 20 s; players the ball only flies over don't
count as touches. Long keeper kicks
from open play (35 m or more after a catch or pickup) are left out the same way. The play that follows still counts."""),
    ("Space created", """Pitch control (Fernández & Bornn) with the pulled defenders where they actually are, minus the
same with them where they would have been. Each spot is weighted by how valuable it is (a surface fitted to
SkillCorner's xThreat) and by whether a teammate can reach it. Unit: xT·m², square meters of space each counted by its
xThreat: 0.5 xT·m² is like 50 m² opened in midfield (xT 0.01) or 5 m² near the edge of the box (xT 0.1). Three
numbers, over the whole pitch: **Gross** (*space opened*), the space the pulls opened; *space covered*, the ground the
pulled defenders now cover that they wouldn't have; and **Net**, opened minus covered. The net is **negative by xThreat
value** when a defender is pulled toward his own goal (tracking a run into the box, say): where he ends up covers ground
with a higher xThreat than the spot he left, so the pull costs the attack more xThreat-weighted space than it opens,
even when it opens more square meters. The contours show the space opened; the
net says whether it outweighed what was covered. The README's figures use the positive part of the net in the
opponent's half. *Usable space* keeps only the part a pass could realistically exploit (see *Comparing the
options*); about half of the opened space is usable at the median."""),
    ("Timeline", """Every play is shown for at least 5 seconds; frames outside the movement's own window are context
only. *Frame 0*, *Start*, *Peak* (most space), *Prime* (where the space the movement designed and the space the defense
left overlap most) and *Pass* jump to those moments. **Go to a moment**: pick a match (its game id is in the list and
after the title), type a clock like 12:34 and press Go; it opens at that time with 10 s before it on the
timeline."""),
    ("Usable space and the star", """Opened space a teammate can use: strong lines where a teammate can get there
first, faint where nobody can. The star is the best spot, inside the opened space, for the teammate who gains most; a
smaller star marks the best runner into another separate pocket of opened space. Never suggested: a mover for space his
own pull opened, the player on the ball, anyone in an offside position, keepers, and center-backs into the final third.
Long passes count as harder: past 25 m, the further the spot from the ball, the less it counts."""),
    ("Where", """The center of the opened space in the opponent's half. Lanes from the attacking team's view: wings
(beyond the edge of the box), half-spaces (between the box edge and the penalty arc), center. Depths: the middle third
of the defense's half, the final third, the penalty box."""),
    ("Where a defender would have been", """A model of each defender's usual spot relative to his team, given the
ball's position and phase of play, learned from the other matches, keeping any offset he already had when the movement
began: a defender who was already out of position (or had swapped sides) isn't credited as pulled for it. Expected
spots never fall off the pitch. Being pulled is not a mistake: he may be doing his job."""),
]


def about_slug(title):
    return "about-" + "".join(ch if ch.isalnum() else "-" for ch in title.lower()).strip("-")


QUICK_HIDDEN = {"Blind review", "Team plays"}      # items for the tabs quick mode doesn't show


def quick_note():
    """What a quick run leaves out, shown at the top of the dashboard in quick mode."""
    src = getattr(core, "PASS_MODEL_SOURCE", "stand-in")
    if src == "unreadable":
        pm = ("The pass model (models/pass_model.pkl) couldn't be read with the installed numpy/scikit-learn, so pass "
              "percentages come from a simple stand-in and are rough.")
    elif src == "stand-in":
        pm = ("The pass model wasn't found (models/pass_model.pkl), so pass percentages come from a simple stand-in "
              "and are rough.")
    else:
        pm = "Pass percentages use the pass model fitted on all 20 matches."
    if getattr(core, "QUICK_BUNDLE", False):
        return (f"**Quick view: {len(match_opts)} of the 20 matches,** with the full run's saved results (every model "
                f"fitted on all 20 matches). {pm} Team plays and the blind review are in the full run "
                f"(`python scripts/run_all.py`).")
    return (f"**Quick run: {len(match_opts)} of 20 matches.** Where each defender would have been is learned from the "
            f"other match only (the full run learns it from the other 19), so some pulls differ from the full "
            f"results. {pm} Team plays and the blind review are in the full run (`python scripts/run_all.py`).")


def about_children():
    """The intro, then every item in alphabetical order, each in its own block with an anchor."""
    kids = [dcc.Markdown(ABOUT_INTRO, className="about-intro")]
    for title, text in sorted(ABOUT_ITEMS, key=lambda t: t[0].lower()):
        if QUICK and title in QUICK_HIDDEN:
            continue
        kids.append(html.Div(dcc.Markdown(f"**{title}.** " + " ".join(text.split())), id=about_slug(title),
                             className="about-item"))
    return kids


app.layout = html.Div(className="shell", children=[
    html.Header(className="topbar", children=[
        html.H1("Space Creation Explorer"),
        dcc.Dropdown(match_opts, START_MATCH, id="match", clearable=False, className="match-select"),
    ]),
    *([dcc.Markdown(quick_note(), className="quick-note")] if QUICK else []),
    html.Details(id="about", className="about", children=[
        html.Summary("About this dashboard: what it measures and how to read it"),
        html.Div(about_children(), className="about-body")]),
    html.Div(className="body", children=[
        html.Aside(className="rail", children=[
            # quick mode (what a grader runs) shows only the individual movements
            dcc.Tabs(id="mode", value="ind" if QUICK else "team", className="mode-tabs", children=(
                [dcc.Tab(label="Individual movements", value="ind", className="mode-tab",
                         selected_className="mode-tab--on")] if QUICK else [
                dcc.Tab(label="Team plays", value="team", className="mode-tab", selected_className="mode-tab--on"),
                dcc.Tab(label="Individual movements", value="ind", className="mode-tab",
                        selected_className="mode-tab--on"),
                dcc.Tab(label="Blind review", value="review", className="mode-tab",
                        selected_className="mode-tab--on")])),
            html.Div(id="list-filters", children=[
            dcc.Checklist([{"label": "Off-ball runs", "value": "off_ball"}, {"label": "Carries", "value": "carry"}],
                          ["off_ball", "carry"], id="kinds", className="pills"),
            dcc.Checklist([{"label": "Opponent's half", "value": "opp"}, {"label": "Pulled a defender", "value": "drag"},
                           {"label": "Build-up", "value": "bu"},
                           {"label": f"Settled possession ({loader.SETTLED_POSS_S:.0f} s+)", "value": "settled"}],
                          ["opp", "drag", "bu", "settled"], id="filters", className="pills"),
            dcc.Dropdown([{"label": lab + ("" if (HAS_VALIDATION or not needs) else "  (run the validation section)"),
                           "value": k, "disabled": bool(needs and not HAS_VALIDATION)} for k, lab, needs in VERIFY_OPTS
                          if not (QUICK and needs and not HAS_VALIDATION)       # quick: no options it can't use
                          and not (QUICK and k.startswith("review"))],          # ...or that belong to the review
                         START_VERIFY, id="verify", clearable=True, placeholder="Verify against known examples…",
                         className="verify-select"),
            dcc.Dropdown([{"label": lab, "value": k} for k, lab in ZONE_OPTS], None, id="zone", clearable=True,
                         placeholder="Space opened in: any zone", className="verify-select"),
            ]),
            dcc.Loading(id="list-loader", type="circle", color="#1f7a6a", className="list-loading", delay_show=300,
                        children=[
            html.Div(id="list-loading", children=[
            html.Div(id="ind-wrap", children=[
                dash_table.DataTable(id="plays", page_size=14, sort_action="native",
                                     # the showcase list keeps its own order
                                     sort_by=[] if START_VERIFY == "showcase" else [{"column_id": "clock",
                                                                                     "direction": "asc"}],
                                     columns=[{"name": "Team", "id": "team"}, {"name": "Player", "id": "player"},
                                              {"name": "", "id": "kind"}, {"name": "Clock", "id": "clock"},
                                              {"name": "Gross", "id": "gross", "type": "numeric"},
                                              {"name": "Net", "id": "net", "type": "numeric"},
                                              {"name": "Where", "id": "where"}],
                                     style_cell_conditional=[
                                         {"if": {"column_id": "team"}, "width": "10%"},
                                         {"if": {"column_id": "player"}, "width": "23%"},
                                         {"if": {"column_id": "kind"}, "width": "8%"},
                                         {"if": {"column_id": "clock"}, "width": "12%"},
                                         {"if": {"column_id": "gross"}, "width": "11%", "textAlign": "right"},
                                         {"if": {"column_id": "net"}, "width": "12%", "textAlign": "right"},
                                         {"if": {"column_id": "where"}, "width": "24%", "paddingLeft": "8px"}],
                                     tooltip_header={"gross": "Space the movement's pulls opened (xT·m²)",
                                                     "net": "Opened minus what the pulled defenders now cover, both "
                                                            "weighted by xThreat (xT·m²); negative when the ground "
                                                            "covered is worth more xThreat than the ground opened"},
                                     tooltip_duration=None,
                                     style_as_list_view=True, style_data_conditional=[], **LIST_TABLE_STYLE)]),
            html.Div(id="team-wrap", children=[
                dash_table.DataTable(id="teamplays", page_size=14, sort_action="native",
                                     sort_by=[{"column_id": "clock", "direction": "asc"}],
                                     columns=[{"name": "Team", "id": "team"}, {"name": "Moves", "id": "moves"},
                                              {"name": "Clock", "id": "clock"}, {"name": "Space (xT·m²)", "id": "space"},
                                              {"name": "Where", "id": "where"}],
                                     style_cell_conditional=[
                                         {"if": {"column_id": "team"}, "width": "13%"},
                                         {"if": {"column_id": "moves"}, "width": "15%", "textAlign": "right"},
                                         {"if": {"column_id": "clock"}, "width": "20%"},
                                         {"if": {"column_id": "space"}, "width": "15%", "textAlign": "right"},
                                         {"if": {"column_id": "where"}, "width": "37%"}],
                                     style_as_list_view=True, style_data_conditional=[], **LIST_TABLE_STYLE)]),
            html.Div(id="plays-status", className="plays-status"),
            html.Div("Where: the lane and depth of the center of the opened space, at the end of the movement "
                     "(L/R = the attack's left/right; mid = middle third of the defense's half, final = final third, "
                     "box = penalty box). A play's summary gives the center at its peak.", className="check-key"),
            ]),
            ]),
            html.Div(id="review-wrap", style={"display": "none"}, className="review-wrap", children=[
                html.Div("Review set", className="slider-label"),
                dcc.Dropdown(id="review-set", clearable=False, placeholder="No review set yet: draw one below",
                             className="verify-select"),
                html.Div(className="review-new", children=[
                    dcc.Input(id="review-n", type="number", min=5, max=400, step=1, value=30, className="review-n"),
                    html.Button("Draw a new review set", id="review-new", className="primary"),
                ]),
                dcc.Checklist([{"label": "Also draw movements the model didn't credit (no contours; measures misses)",
                                "value": "uncredited"}], ["uncredited"], id="review-uncredited",
                              className="review-stage"),
                html.Div(id="review-bar", className="review-bar", style={"display": "none"},
                         children=[html.Div(className="review-bar-fill"), html.Span("Drawing a new set…")]),
                html.Div(id="review-set-status", className="plays-status"),
                dash_table.DataTable(id="reviewcases", page_size=15,
                                     columns=[{"name": "Case", "id": "case_id"}, {"name": "Clock", "id": "clock"},
                                              {"name": "Player", "id": "player"}, {"name": "Team", "id": "team"},
                                              {"name": "", "id": "status"}],
                                     style_cell_conditional=[
                                         {"if": {"column_id": "case_id"}, "width": "14%"},
                                         {"if": {"column_id": "clock"}, "width": "22%"},
                                         {"if": {"column_id": "player"}, "width": "32%"},
                                         {"if": {"column_id": "team"}, "width": "20%"},
                                         {"if": {"column_id": "status"}, "width": "12%", "textAlign": "center"}],
                                     style_as_list_view=True, style_data_conditional=[], **LIST_TABLE_STYLE),
                html.Div("✓ every question answered · ½ blind questions answered. Cases are shuffled, and nothing "
                         "about the model shows until you reveal it.", className="check-key"),
            ]),
            html.Div(className="jump", id="jump-wrap", children=[
                html.Label("Go to a moment", htmlFor="clock"),
                html.Div(className="jump-row", children=[dcc.Input(id="clock", placeholder="12:34"),
                                                         html.Button("Go", id="go")]),
            ]),
        ]),
        html.Main(className="stage", children=[
            html.Div(className="stage-head", children=[
                html.Div(id="play-title", className="play-title", children="Pick a play from the list"),
                html.Div(id="frame-title", className="frame-title"),
            ]),
            dcc.Markdown(id="play-notice", className="play-notice", style={"display": "none"}),
            html.Div(className="pitch-wrap", children=[
                dcc.Graph(id="pitch", className="pitch", config=dict(displaylogo=False, scrollZoom=False,
                                                                      modeBarButtonsToRemove=["select2d", "lasso2d"])),
                # the spinner sits in the middle of the pitch while a play is computed
                html.Div(className="pitch-spinner", children=dcc.Loading(
                    html.Div(id="load-status", className="load-status"), type="circle", color="#1f7a6a")),
            ]),
            html.Div(className="transport", children=[
                html.Button("⏮", id="back", title="Back one frame"),
                html.Button("Play", id="play", className="primary"),
                html.Button("⏭", id="fwd", title="Forward one frame"),
                dcc.Dropdown([{"label": "0.5×", "value": 200}, {"label": "1×", "value": 100},
                              {"label": "2×", "value": 50}], 100, id="speed", clearable=False, className="speed"),
                html.Div(className="jumps", children=[html.Button("Frame 0", id="j-zero"), html.Button("Start", id="j-start"), html.Button("Peak", id="j-peak"),
                                                      html.Button("Prime", id="j-prime"), html.Button("Pass", id="j-pass")]),
            ]),
            html.Div(className="timeline-row", children=[
                dcc.Slider(id="frame", min=0, max=1, step=1, value=0, marks=None, updatemode="drag",
                           className="timeline"),
                html.Div(id="clockff", className="clockff", title="Match clock: minutes:seconds:frame (10 a second)")]),
            # filled straight into the page by space.legend (Markdown's HTML parser drops the swatches' SVG)
            html.Div(id="legend", className="legend"), dcc.Store(id="legend-sink"),
            html.Div(className="moment-wrap", children=[
                html.H2("Where teammates should go at this moment"),
                dcc.Markdown(id="moment", className="moment", dangerously_allow_html=True),
            ]),
        ]),
        html.Aside(className="side", children=[
            html.Div(id="side-review", style={"display": "none"}, className="review-panel", children=[
                html.H2("Blind review"),
                html.Div(id="review-head", className="review-head"),
                html.Div(className="review-nav", children=[html.Button("← Previous", id="review-prev"),
                                                           html.Button("Next →", id="review-next")]),
                html.P("Watch the play (the model is hidden at first), then reveal the model and answer. Each "
                       "question checks the model for a false positive or a false negative; cases the model didn't "
                       "credit only get the questions that apply.", className="hint"),
                html.Div(id="review-qs-blind", className="review-qs", style={"display": "none"}),
                html.Button("Reveal the model", id="review-reveal", className="primary review-reveal"),
                html.Div(id="review-qs-revealed", className="review-qs"),
                html.Button("Model right: fill the answers", id="review-good-after", className="review-good",
                            title="Every answer that says the model got it right (real run, pull real and his, no "
                                  "defender missed, space right, suggestion sensible, call right, no data issue)"),
                dcc.Textarea(id="review-notes", placeholder="Notes (good examples for the video, odd cases…)",
                             className="review-notes"),
                html.Div(className="review-nav", children=[html.Button("← Previous", id="review-prev2"),
                                                           html.Button("Next →", id="review-next2")]),
                html.Div(id="review-saved", className="review-saved"),
                html.Details(className="review-box", children=[
                    html.Summary("Results so far"),
                    html.Button("Update results", id="review-tally"),
                    dcc.Markdown(id="review-results", className="review-results")]),
                html.Details(className="review-box", children=[
                    html.Summary("Edit the checklist"),
                    html.Div(id="review-editor"),
                    dcc.Input(id="review-newq", placeholder="New question, answered yes / no / unsure",
                              className="review-newq", debounce=False),
                    dcc.RadioItems([{"label": "Every case", "value": "all"},
                                    {"label": "Cases the model credits", "value": "credited"},
                                    {"label": "Cases it doesn't", "value": "uncredited"}], "all",
                                   id="review-newq-stage", className="review-stage"),
                    html.Button("Add question", id="review-addq"),
                    html.P("Deleting a question hides it from the checklist and the results; answers already given "
                           "stay in each set's answers.csv.", className="hint")]),
            ]),
            html.Div(id="side-normal", children=[
            html.H2("This play"),
            # filled straight into the page by space.timeline (dcc.Markdown's HTML parser drops parts of the table)
            html.Div(id="summary", className="summary"), dcc.Store(id="summary-sink"),
            html.H2("Selected player"),
            dcc.Markdown(id="player-card", className="summary"),
            html.H2("On the pitch"),
            dcc.Checklist([{"label": n, "value": k} for k, n in PITCH_ITEMS], [k for k, _ in PITCH_ITEMS], id="items",
                          className="layers"),
            html.H2("Verify"),
            dcc.Checklist([{"label": n, "value": k} for k, n in VERIFY_LAYERS], [], id="vlayers", className="layers"),
            html.H2("Layers"),
            dcc.Checklist([{"label": n, "value": k} for k, n in LAYERS],
                          [k for k in DEFAULT_LAYERS if k in dict(LAYERS)], id="layers", className="layers"),
            html.Div("Contour line strength", className="slider-label"),
            dcc.Slider(id="contour-alpha", min=0.2, max=1, step=0.05, value=0.7, marks={0.2: "faint", 1: "strong"},
                       className="contour-slider"),
            dcc.Checklist([{"label": "Shade the space inside the contours", "value": "fill"}], ["fill"], id="contour-fill",
                          className="layers"),
            html.P("Click a player on the pitch to follow him. Click him again to let go.", className="hint"),
            ]),
        ]),
    ]),
    dcc.Store(id="blind", data=False), dcc.Store(id="review-case"), dcc.Store(id="review-qv", data=0),
    dcc.Store(id="playdata"), dcc.Store(id="selected"), dcc.Store(id="expanded"), dcc.Store(id="teamstyles", data=team_styles(match_opts[0]["value"] if match_opts else None)),
    dcc.Interval(id="tick", interval=100, disabled=True),
])


# ---------------------------------------------------------------------------------------------------------------------
# Server callbacks (only when something new must be computed)
# ---------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=64)
def plays_for(mid, kinds, filters, verify=None, zone=None):
    R = core.RUNS[(core.RUNS.match_id == mid) & core.RUNS.kind.isin(kinds) & ~no_corner_mask(core.RUNS)]
    if getattr(core, "STAND_OUT_ONLY", False) and "abnormal" in R and not verify:
        R = R[R.abnormal.fillna(True).astype(bool)]   # only movements that stand out from the team's shift are runs
    if not verify:
        R = R[loader.long_enough(R)]                  # no single-frame windows (start, peak and pass together)
    if zone and "space_lane" in R:
        R = R[[zone_ok(l, d, zone) for l, d in zip(R.space_lane, R.space_depth)]]
    if verify:                                    # verifying: only the known examples, other filters ignored
        R = R[verify_mask(verify).reindex(R.index, fill_value=False)]
        filters = ()
        if verify == "not_sk":                    # biggest space first, to check the headline examples
            R = R.sort_values("created_opp_half", ascending=False)
        if verify == "showcase":                  # the showcase file's own order
            R = R.loc[[k for k in SHOWCASE if k in R.index]]
    if "opp" in filters:
        R = R[R.attacking_half]
    if "drag" in filters:
        R = R[R.n_dragged > 0]
    if "bu" in filters:
        R = R[R.phase.isin(core.BUILDUP_PHASES)]
    if "settled" in filters and "poss_spell_s" in R:
        R = R[~(R.poss_spell_s < loader.SETTLED_POSS_S)]       # unknown spells are kept
    R = R.sort_values("created_opp_half", ascending=False).head(300)
    if verify == "showcase":
        R = R.loc[[k for k in SHOWCASE if k in R.index]]
    elif verify != "not_sk":                      # chronological, except when hunting the biggest untagged examples
        R = R.sort_values(["period", "frame_start"])
    return [dict(id=int(k), team=club_code(r.team_id), player=name(r.player_id),
                 kind="carry" if r.kind == "carry" else "run",
                 clock=clock_of(mid, r.frame_start, r.period), gross=(round(float(r.created_gross), 3) if pd.notna(getattr(r, "created_gross", np.nan))
                        else None), net=round(float(r.created), 3),
                 where=where_short(getattr(r, "space_lane", ""), getattr(r, "space_depth", "")))
            for k, r in zip(R.index, R.itertuples())]


@lru_cache(maxsize=64)
def teamplays_for(mid, kinds, filters, verify=None, zone=None):
    T = team_plays_for_match(mid)
    if not len(T):
        return []
    R = core.RUNS
    vm = verify_mask(verify) if verify else None
    if verify:
        filters = ()
    keep = []
    for k, t in T.iterrows():
        m = R.loc[t.members]
        m = m[m.kind.isin(kinds)]
        if not len(m):
            continue
        if vm is not None and not vm.reindex(m.index, fill_value=False).any():
            continue
        if "opp" in filters and not m.attacking_half.any():
            continue
        if "drag" in filters and not (m.n_dragged > 0).any():
            continue
        if "bu" in filters and not m.phase.isin(core.BUILDUP_PHASES).any():
            continue
        if "settled" in filters and "poss_spell_s" in m and (m.poss_spell_s < loader.SETTLED_POSS_S).all():
            continue
        lane, depth = main_zone(m)
        if not zone_ok(lane, depth, zone):
            continue
        keep.append(dict(id=f"{mid}:{k}", team=club_code(t.team_id), moves=int(t.n_moves),
                         clock=clock_of(mid, t.frame_start, t.period), space=round(float(t.space), 3),
                         where=where_short(lane, depth)))
    return keep


@app.callback(Output("plays", "data"), Output("teamplays", "data"), Output("plays-status", "children"),
              Input("match", "value"), Input("kinds", "value"), Input("filters", "value"), Input("mode", "value"),
              Input("verify", "value"), Input("zone", "value"))
def update_plays(mid, kinds, filters, mode, verify, zone):
    if mid is None:
        return [], [], ""
    k, f = tuple(sorted(kinds or [])), tuple(sorted(filters or []))
    try:
        ind = plays_for(int(mid), k, f, verify, zone)
        team = teamplays_for(int(mid), k, f, verify, zone)
    except Exception as exc:                       # never fail silently
        return [], [], f"Couldn't build the list: {exc!r}"
    n = len(team) if mode == "team" else len(ind)
    what = "team play" if mode == "team" else "movement"
    msg = f"{n} {what}{'s' if n != 1 else ''} in this match"
    if verify:
        lab = dict((a, b) for a, b, _ in VERIFY_OPTS).get(verify, verify)
        msg += f" · verifying: {lab} (other filters ignored)"
    if zone:
        msg += f" · space mostly in: {dict(ZONE_OPTS).get(zone, zone).lower()}"
    return ind, team, msg


@app.callback(Output("ind-wrap", "style"), Output("team-wrap", "style"), Input("mode", "value"))
def show_list(mode):
    return ({"display": "none"}, {}) if mode == "team" else ({}, {"display": "none"})


def fresh(play):
    """A copy with a new stamp, so reopening the same play still sends it back to frame 0."""
    return dict(play, opened=time.time())


@app.callback(Output("playdata", "data"), Output("load-status", "children"), Output("selected", "data"),
              Input("plays", "active_cell"), Input("teamplays", "active_cell"), Input("go", "n_clicks"),
              State("plays", "derived_viewport_data"), State("teamplays", "derived_viewport_data"),
              State("match", "value"), State("clock", "value"), prevent_initial_call=True)
def load_play(cell, tcell, _go, view, tview, mid, clock):
    if dash_ctx.triggered_id == "teamplays":
        if not tcell or not tview or tcell["row"] >= len(tview):
            return no_update, no_update, no_update
        m, k = tview[tcell["row"]]["id"].split(":")
        return fresh(precompute_teamplay(int(m), int(k))), "", None
    if dash_ctx.triggered_id == "go":
        try:
            trk = CTX.get(mid).trk
            parts = clock.strip().upper().split()
            mm, ss = map(int, parts[-1].split(":"))
            # the clock tells the half: under 45:00 is the first, 45:00 on the second (an old-style "P1 47:10"
            # still reaches first-half stoppage time)
            p = int(parts[0][1]) if len(parts) > 1 and parts[0].startswith("P") else (1 if mm < 45 else 2)
            f = trk.frames[trk.period == p].min() + ((mm * 60 + ss) - (45 * 60 if p == 2 else 0)) * core.FPS
            i0 = int(np.clip(np.searchsorted(trk.frames, f), 0, len(trk.frames) - 1))
        except Exception:
            return no_update, "Type a clock like 12:34", no_update
        return fresh(precompute_free(int(mid), i0)), "", None
    if not cell or not view or cell["row"] >= len(view):
        return no_update, no_update, no_update
    k = int(view[cell["row"]]["id"])
    return fresh(READY[k] if k in READY else precompute_play(k)), "", None



# ---------------------------------------------------------------------------------------------------------------------
# Blind review: draw a sample, watch each play with the model hidden, answer the checklist, reveal, answer the rest
# ---------------------------------------------------------------------------------------------------------------------
YNU = [{"label": "Yes", "value": "y"}, {"label": "No", "value": "n"}, {"label": "Unsure", "value": "u"}]
STATUS_MARK = {"done": "✓", "blind": "½", "": ""}


def review_clock(mid, frame):
    trk = CTX.get(int(mid)).trk
    return core.match_clock(trk, int(trk.idx(int(frame))))


@app.callback(Output("list-filters", "style"), Output("list-loading", "style"), Output("review-wrap", "style"),
              Output("jump-wrap", "style"), Output("side-normal", "style"), Output("side-review", "style"),
              Output("blind", "data", allow_duplicate=True), Input("mode", "value"), prevent_initial_call="initial_duplicate")
def review_mode(mode):
    hide, show = {"display": "none"}, {}
    if mode == "review":
        return hide, hide, show, hide, hide, show, no_update
    return show, show, hide, show, show, hide, False


app.clientside_callback("function (n) { return n ? {} : window.dash_clientside.no_update; }",
                        Output("review-bar", "style", allow_duplicate=True), Input("review-new", "n_clicks"),
                        prevent_initial_call=True)


@app.callback(Output("review-set", "options"), Output("review-set", "value"), Output("review-set-status", "children"),
              Output("review-bar", "style", allow_duplicate=True),
              Input("mode", "value"), Input("review-new", "n_clicks"), State("review-n", "value"),
              State("review-set", "value"), State("review-uncredited", "value"), prevent_initial_call="initial_duplicate")
def review_sets(mode, new, n, current, uncredited):
    msg = ""
    if dash_ctx.triggered_id == "review-new":
        try:
            # one runner and one pulled defender per case: no team plays (review set 10)
            current = review.new_set(core, int(n or 30), team_plays=None,
                                     include_uncredited="uncredited" in (uncredited or []))
            msg = f"New set {current} drawn from {core.RUNS.match_id.nunique()} matches."
        except Exception as exc:
            msg = f"Couldn't draw a set: {exc!r}"
    sets = review.list_sets(core)
    if current not in sets:
        current = sets[0] if sets else None
    return [{"label": s_, "value": s_} for s_ in sets], current, msg, {"display": "none"}


@app.callback(Output("reviewcases", "data"), Input("review-set", "value"), Input("review-saved", "children"))
def review_list(name, _saved):
    if not name:
        return []
    C = review.cases(core, name)
    st = review.status(core, name)
    code = {n_: club_code(t) for t, n_ in core.team_names.items()}
    return [dict(case_id=r.case_id, clock=r.clock, player=r.player, team=code.get(r.team, r.team),
                 status=STATUS_MARK.get(st.get(r.case_id, ""), "")) for r in C.itertuples()]


@app.callback(Output("playdata", "data", allow_duplicate=True), Output("review-case", "data"),
              Output("blind", "data", allow_duplicate=True), Output("selected", "data", allow_duplicate=True),
              Output("load-status", "children", allow_duplicate=True),
              Input("reviewcases", "active_cell"), Input("review-prev", "n_clicks"), Input("review-next", "n_clicks"),
              Input("review-prev2", "n_clicks"), Input("review-next2", "n_clicks"),
              State("reviewcases", "derived_viewport_data"), State("reviewcases", "data"),
              State("review-case", "data"), State("review-set", "value"), prevent_initial_call=True)
def review_open(cell, _prev, _next, _prev2, _next2, view, rows, cur, name):
    if not name or not rows:
        return (no_update,) * 5
    ids = [r["case_id"] for r in rows]
    if dash_ctx.triggered_id == "reviewcases":
        if not cell or not view or cell["row"] >= len(view):
            return (no_update,) * 5
        cid = view[cell["row"]]["case_id"]
    else:
        k = ids.index(cur["case_id"]) if cur and cur.get("set") == name and cur["case_id"] in ids else -1
        k = k - 1 if dash_ctx.triggered_id in ("review-prev", "review-prev2") else k + 1
        cid = ids[max(0, min(k, len(ids) - 1))]
    C = review.cases(core, name).set_index("case_id")
    case = C.loc[cid].rename(cid)
    if case.kind == "team play":                    # find the team play again by team and start frame
        T = team_plays_for_match(int(case.match_id))
        m = T[T.team_id == case.team_id] if "team_id" in case else T
        if not len(m):
            return no_update, no_update, no_update, no_update, f"{cid}: this team play isn't in the current results"
        k = (m.frame_start - int(case.frame_start)).abs().idxmin()
        play = precompute_teamplay(int(case.match_id), k)
    else:
        idx = review.run_index(core, case)
        if idx is None:
            return no_update, no_update, no_update, no_update, f"{cid}: this movement isn't in the current results"
        did = case.get("defender_id") if "defender_id" in case else None
        did = int(did) if did is not None and pd.notna(did) and int(did) > 0 else None
        play = precompute_play(idx, did)              # one runner and one pulled defender (review sets from set 11)
    revealed = str(review.answers(core, name).at[cid, "revealed"]).lower() == "true"
    return (fresh(play), dict(set=name, case_id=cid, n=len(ids), k=ids.index(cid) + 1), not revealed, None, "")


@app.callback(Output("list-loader", "display"), Output("match", "disabled"), Input("mode", "value"))
def review_mode_lock(mode):           # the list spinner and the match picker belong to the other tabs
    return ("hide", True) if mode == "review" else ("auto", False)


@app.callback(Output("review-prev", "disabled"), Output("review-prev2", "disabled"),
              Output("review-next", "disabled"), Output("review-next2", "disabled"), Input("review-case", "data"))
def review_nav_enabled(cur):          # grayed out on the first and last case
    if not cur:
        return True, True, True, True
    first, last = cur.get("k", 1) <= 1, cur.get("k", 1) >= cur.get("n", 1)
    return first, first, last, last


@app.callback(Output("blind", "data", allow_duplicate=True), Input("review-reveal", "n_clicks"),
              State("review-case", "data"), prevent_initial_call=True)
def review_reveal(n, cur):
    if not n or not cur:
        return no_update
    review.save_answers(core, cur["set"], cur["case_id"], {"revealed": True})
    return False


@app.callback(Output("review-head", "children"), Output("review-qs-blind", "children"),
              Output("review-qs-revealed", "children"), Output("review-notes", "value"),
              Output("review-reveal", "disabled"), Output("review-editor", "children"),
              Input("review-case", "data"), Input("blind", "data"), Input("review-qv", "data"))
def review_panel(cur, blind, _qv):
    qs = review.questions(core)
    editor = [html.Div(className="review-edit-row", children=[
        html.Span({"credited": "Credited · ", "uncredited": "Not credited · "}.get(q.get("applies"), "All · ")
                  + q["text"]),
        html.Button("Delete", id={"type": "rq-del", "q": q["id"]}, className="review-del")]) for q in qs]
    if not cur:
        return "Pick a case from the list.", [], [], "", True, editor
    a = review.answers(core, cur["set"])
    row = a.loc[cur["case_id"]] if cur["case_id"] in a.index else {}
    C = review.cases(core, cur["set"]).set_index("case_id")
    case = C.loc[cur["case_id"]] if cur["case_id"] in C.index else pd.Series(dtype=object)

    def block(stage, disabled):
        return [html.Div(className="review-q" + (" review-q--off" if disabled else ""), children=[
            html.Div(q["text"], className="review-q-text"),
            dcc.RadioItems(value=(str(row.get(q["id"], "")) or None) if len(row) else None,
                           id={"type": "rq", "q": q["id"]}, inline=True, className="review-ynu",
                           inputStyle={"marginRight": "4px"}, labelStyle={"marginRight": "14px"},
                           options=[dict(o, disabled=disabled) for o in YNU])])
            for q in qs if (q["stage"] == "blind") == (stage == "blind") and review.applies(q, case)]

    head = f"Case {cur['case_id']} · {cur['k']} of {cur['n']}" + ("" if blind else " · model shown")
    if not blind:                                   # say what the model decided, so an empty pitch isn't a puzzle
        if cur["case_id"] in C.index:
            head = [html.Div(head), dcc.Markdown(review.model_call(C.loc[cur["case_id"]]), className="review-call")]
    notes = str(row.get("notes", "")) if len(row) else ""
    # nothing to answer before the reveal: which questions a case gets would give away whether the model credits it
    qs_after = ([html.P("Reveal the model to answer.", className="hint")] if blind
                else block("revealed", False))
    return head, block("blind", not blind), qs_after, notes, not blind, editor


# One click for a case the model got right (checklist 2). Only the questions shown for the case are filled; anything
# else already answered is left as it is. Filling the radios triggers review_save, so the answers are saved at once.
GOOD_AFTER = {"run_real": "y", "pull_real": "y", "dragged_correct": "y", "missed_defender": "n", "space_correct": "y",
              "suggestion_sensible": "y", "contested_correct": "y", "data_issue": "n"}


@app.callback(Output({"type": "rq", "q": ALL}, "value", allow_duplicate=True),
              Input("review-good-after", "n_clicks"),
              State({"type": "rq", "q": ALL}, "id"), State({"type": "rq", "q": ALL}, "value"),
              State("review-case", "data"), prevent_initial_call=True)
def review_good(_a, ids, values, cur):
    if not cur or not ids:
        return no_update
    return [GOOD_AFTER.get(i["q"], v) for i, v in zip(ids, values)]


@app.callback(Output("review-good-after", "disabled"), Input("blind", "data"), Input("review-case", "data"))
def review_good_enabled(blind, cur):       # the answers need the reveal
    return (not cur) or bool(blind)


@app.callback(Output("review-saved", "children"), Input({"type": "rq", "q": ALL}, "value"),
              Input("review-notes", "n_blur"), State("review-notes", "value"), State({"type": "rq", "q": ALL}, "id"),
              State("review-case", "data"), prevent_initial_call=True)
def review_save(values, _blur, notes, ids, cur):           # notes are saved when you click away from the box
    if not cur:
        return no_update
    vals = {i["q"]: v for i, v in zip(ids, values) if v is not None}
    if dash_ctx.triggered_id == "review-notes":
        vals["notes"] = notes or ""
    if not vals:
        return no_update
    review.save_answers(core, cur["set"], cur["case_id"], vals)
    return f"Saved {time.strftime('%H:%M:%S')}"


@app.callback(Output("review-qv", "data"), Output("review-newq", "value"),
              Input("review-addq", "n_clicks"), Input({"type": "rq-del", "q": ALL}, "n_clicks"),
              State("review-newq", "value"), State("review-newq-stage", "value"), State("review-qv", "data"),
              prevent_initial_call=True)
def review_edit(_add, dels, text, stage, qv):
    t = dash_ctx.triggered_id
    if t == "review-addq":
        if not text or not text.strip():
            return no_update, no_update
        review.add_question(core, text, stage)
        return (qv or 0) + 1, ""
    if isinstance(t, dict) and t.get("type") == "rq-del" and any(dels):
        if not dash_ctx.triggered[0]["value"]:
            return no_update, no_update
        review.delete_question(core, t["q"])
        return (qv or 0) + 1, no_update
    return no_update, no_update


@app.callback(Output("review-results", "children"), Input("review-tally", "n_clicks"), State("review-set", "value"),
              prevent_initial_call=True)
def review_results(_n, name):
    if not name:
        return "No review set yet."
    _, md = review.tally(core, name)
    md = md.replace("\n## ", "\n##### ").replace("# Blind review: ", "#### ", 1)
    return md + f"\n\nSaved to `{(review.root(core) / name / 'summary.md')}`."


@app.callback(Output("j-peak", "style"), Output("j-prime", "style"), Output("j-pass", "style"), Input("blind", "data"))
def review_hide_jumps(blind):
    s_ = {"display": "none"} if blind else {}
    return s_, s_, s_




# ---------------------------------------------------------------------------------------------------------------------
# Browser callbacks (assets/space.js): drawing, playback, selection
# ---------------------------------------------------------------------------------------------------------------------
app.clientside_callback(ClientsideFunction("space", "render"),
                        Output("pitch", "figure"), Output("moment", "children"), Output("frame-title", "children"),
                        Output("player-card", "children"),
                        Input("playdata", "data"), Input("frame", "value"), Input("layers", "value"),
                        Input("items", "value"), Input("vlayers", "value"), Input("selected", "data"),
                        Input("expanded", "data"), Input("contour-alpha", "value"), Input("contour-fill", "value"),
                        Input("blind", "data"))
app.clientside_callback(ClientsideFunction("space", "legend"), Output("legend-sink", "data"),
                        Input("layers", "value"), Input("items", "value"), Input("selected", "data"),
                        Input("playdata", "data"), Input("blind", "data"))
app.clientside_callback(ClientsideFunction("space", "highlightRow"), Output("plays", "style_data_conditional"),
                        Input("plays", "active_cell"), Input("teamstyles", "data"), State("plays", "derived_viewport_data"))
app.clientside_callback(ClientsideFunction("space", "highlightRow"), Output("teamplays", "style_data_conditional"),
                        Input("teamplays", "active_cell"), Input("teamstyles", "data"),
                        State("teamplays", "derived_viewport_data"))
@app.callback(Output("teamstyles", "data"), Input("match", "value"))
def _team_styles(mid):
    return team_styles(mid)


app.clientside_callback(ClientsideFunction("space", "timeline"),
                        Output("frame", "max"), Output("frame", "marks"), Output("summary-sink", "data"),
                        Output("play-title", "children"), Output("play-title", "style"), Input("playdata", "data"),
                        Input("blind", "data"))
app.clientside_callback(ClientsideFunction("space", "notice"),
                        Output("play-notice", "children"), Output("play-notice", "style"), Input("playdata", "data"),
                        Input("blind", "data"))
app.clientside_callback(ClientsideFunction("space", "clockff"), Output("clockff", "children"),
                        Input("frame", "value"), State("playdata", "data"))
app.clientside_callback(ClientsideFunction("space", "move"), Output("frame", "value"),
                        Input("playdata", "data"), Input("tick", "n_intervals"), Input("back", "n_clicks"),
                        Input("fwd", "n_clicks"), Input("j-zero", "n_clicks"), Input("j-start", "n_clicks"),
                        Input("j-peak", "n_clicks"),
                        Input("j-prime", "n_clicks"), Input("j-pass", "n_clicks"), State("frame", "value"),
                        State("frame", "max"))
app.clientside_callback(ClientsideFunction("space", "playpause"),
                        Output("tick", "disabled"), Output("play", "children"), Output("tick", "interval"),
                        Input("play", "n_clicks"), Input("speed", "value"), State("tick", "disabled"))
# Selecting a runner (pitch click: star, player or the space; a name in the table is handled in space.js); Play and
# a new play go back to the best runner
app.clientside_callback(ClientsideFunction("space", "select"), Output("selected", "data", allow_duplicate=True),
                        Output("expanded", "data", allow_duplicate=True),
                        Input("pitch", "clickData"), State("selected", "data"), State("expanded", "data"),
                        State("playdata", "data"), State("frame", "value"), prevent_initial_call=True)
app.clientside_callback("""function (n, data) {
    return [null, null];
}""", Output("selected", "data", allow_duplicate=True), Output("expanded", "data", allow_duplicate=True),
                        Input("play", "n_clicks"), Input("playdata", "data"), prevent_initial_call=True)

_LOADED = []


@app.server.before_request
def _log_load_time():                # once: how long from starting the app to the dashboard's first page request
    from flask import request
    if not _LOADED and request.path == "/_dash-layout":
        _LOADED.append(True)
        secs = time.time() - T_START
        print(f"Dashboard loaded in {secs:.1f} s ({int(secs // 60)} min {secs % 60:.0f} s) from start to the first "
              "page request", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Preloading, in the background as soon as the server is up (quick mode, or whenever there is a showcase list):
# 1. every loaded match's tracking (the slow part of the first click in a match: any play a grader picks then opens in
#    a few seconds), starting with the match the dashboard opens on;
# 2. the showcase plays, in the list's order, which then open at once.
# ---------------------------------------------------------------------------------------------------------------------
READY: dict = {}
PRELOAD = 15        # how many showcase plays to prepare (0 = none)
PRELOAD_MATCHES = 3  # tracking kept in memory for this many matches (CTX's size); quick mode has 2
SHOWCASE_SAVED = "showcase_plays.json.gz"   # scripts/export_showcase.py: showcase plays worked out ahead


def load_saved_showcase():
    """Showcase plays saved in quick_results/ by scripts/export_showcase.py: they open at once, nothing to compute."""
    f = core.OUT_DIR / SHOWCASE_SAVED
    if not (getattr(core, "QUICK_BUNDLE", False) and f.exists()):
        return
    try:
        import gzip
        import json
        d = json.loads(gzip.decompress(f.read_bytes()))
        if str(d.get("pipeline_version")) != str(core.PIPELINE_VERSION):
            print(f"{SHOWCASE_SAVED} is from another pipeline version; showcase plays will be computed", flush=True)
            return
        READY.update({int(k): v for k, v in d["plays"].items()})
        n = sum(k in READY for k in SHOWCASE)
        print(f"Showcase plays saved ahead: {n} of {len(SHOWCASE[:PRELOAD])}", flush=True)
    except Exception as exc:
        print(f"Couldn't read {SHOWCASE_SAVED} ({exc!r}); showcase plays will be computed", flush=True)


load_saved_showcase()


def preload_showcase():
    """1. the opening match's tracking; 2. showcase plays not saved ahead (their matches' tracking comes with them);
    3. the other matches' tracking."""
    t0 = time.time()

    def warm(mid):
        try:
            CTX.get(int(mid))
            print(f"Tracking ready for match {mid} ({time.time() - t0:.0f} s)", flush=True)
        except Exception as exc:
            print(f"Couldn't preload match {mid}: {exc!r}", flush=True)

    if START_MATCH is not None:
        warm(START_MATCH)
    todo = [k for k in SHOWCASE[:PRELOAD] if k not in READY]
    for n, k in enumerate(todo, 1):
        try:
            READY[k] = precompute_play(k)
        except Exception as exc:                      # a play that fails here is computed on click as usual
            print(f"Showcase play {n} couldn't be prepared: {exc!r}", flush=True)
            continue
        print(f"Showcase plays computed: {n} of {len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    for m in [o["value"] for o in match_opts if o["value"] != START_MATCH][:PRELOAD_MATCHES - 1]:
        warm(m)


if __name__ == "__main__":
    # only in the process that serves the pages (with --debug, the reloader's child)
    serving = not args.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    if serving and (QUICK or SHOWCASE):
        threading.Thread(target=preload_showcase, daemon=True).start()
    if SPLASH is not None:          # hand the port over: the loading page reloads into the dashboard on its own
        SPLASH.stop()
    print(f"Server ready after {time.time() - T_START:.1f} s; waiting for the browser", flush=True)
    app.run(debug=args.debug, port=args.port)
