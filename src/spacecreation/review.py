"""Blind review: samples of movements to judge by eye in the dashboard, the checklist, the answers and the tally.

Everything lives in data/reviews/ (data/quick/reviews/ in quick mode):

    questions.json          the checklist, shared by every review set (add or delete questions from the dashboard)
    <set>/cases.csv         one review set: the sampled movements, with the model's own answers (never shown blind)
    <set>/answers.csv       the reviewer's answers, one row per case, one column per question (+ revealed, notes, updated)
    <set>/summary.md        the tally, written each time "Update results" is pressed

A new set can be drawn at any time; older sets are kept. Answers are "y", "n" or "u" (unsure; left out of the rates).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_QUESTIONS = [
    # Checklist 2 (2026-12-09): every question is answered with the model on screen, and each one measures a false
    # positive or a false negative. "applies" says which cases ask it: "credited" (the model marks a pulled defender),
    # "uncredited" (it marks none) or "all".
    dict(id="run_real", stage="revealed", applies="all", compare=None,
         text="Is this a real run or carry: does it stand out from his team's movement (not tracking back, not just "
              "moving with the play)?"),
    dict(id="pull_real", stage="revealed", applies="credited", compare=None,
         text="Was every marked defender really pulled out of position (not just holding his place or following "
              "his man as usual)?"),
    dict(id="dragged_correct", stage="revealed", applies="credited", compare=None,
         text="Was it this movement that pulled each of them (not another attacker or the player on the ball)?"),
    dict(id="missed_defender", stage="revealed", applies="all", compare=None,
         text="Did this movement pull a defender the model doesn't count?"),
    dict(id="space_correct", stage="revealed", applies="credited", compare=None,
         text="Is the marked space (the contours) where their pulls actually opened space?"),
    dict(id="suggestion_sensible", stage="revealed", applies="credited", compare=None,
         text="Is the suggested teammate (the star) a sensible runner into that space?"),
    dict(id="contested_correct", stage="revealed", applies="credited", compare=None,
         text="Is the open / contested call on the suggestion right?"),
    dict(id="data_issue", stage="revealed", applies="all", compare=None,
         text="Does the tracking or tagging look wrong (a missing, frozen or ghost player, a wrong possession)?"),
]
CHECKLIST_VERSION = 2
# 2026-12-10: cases show every defender the movement is credited with again, so "missed defender" means something
# on credited cases; the pull questions are worded for several. Old wording is replaced on load (answers kept).
PER_DEFENDER = False
_REWORDED = {
    "Was the marked defender really pulled out of position (not just holding his place or following his man as usual)?":
        "pull_real",
    "Was it this movement that pulled him (not another attacker or the player on the ball)?": "dragged_correct",
    "Is the marked space (the contours) where his pull actually opened space?": "space_correct",
}   # checklist 1 had blind questions answered before the reveal; sets drawn before the switch
                        # keep their answers, and the list of plays already reviewed starts over (see fresh_since)
COMPARE = {  # the model's answer for blind questions that can be checked against it
    "pulled": ("Model credits a pulled defender", lambda c: c.n_dragged > 0),
    "space": ("Model credits space in the opponent's half", lambda c: c.created_opp_half > MIN_SPACE),
}
MIN_SPACE = 0.0005   # below this, a movement's space is rounding noise and counts as none
OVERLAP_GAP_S = 2.0  # a set never holds two cases from the same moment: same match, windows within this of each other
                     # (two players pulling defenders in one attack, or a movement and its team play; review set 4)


class _Taken:
    """Windows already in the set (and in earlier sets), by match, to keep each moment in at most one case."""

    def __init__(self, fps=10):
        self.by_match, self.gap = {}, int(OVERLAP_GAP_S * fps)

    def clash(self, m, f0, f1):
        return any(f0 <= b + self.gap and f1 >= a - self.gap for a, b in self.by_match.get(int(m), ()))

    def add(self, m, f0, f1):
        self.by_match.setdefault(int(m), []).append((int(f0), int(f1)))


def _draw(pool, k, taken, rng):
    """Up to k rows of `pool` in random order, skipping any whose window clashes with one already taken."""
    out = []
    for idx in rng.permutation(pool.index.to_numpy()) if len(pool) else []:
        if len(out) >= k:
            break
        r = pool.loc[idx]
        if taken.clash(r.match_id, r.frame_start, r.frame_end):
            continue
        taken.add(r.match_id, r.frame_start, r.frame_end)
        out.append(idx)
    return pool.loc[out]

# With movements the model didn't credit (checklist 2: false positives and false negatives): mostly random draws, so the
# rates mean something; a few "top" cases for examples and a few with poor tracking.
STRATA = [("top", 0.1), ("random credited", 0.45), ("random not credited", 0.4), ("low data quality", 0.05)]
ANSWER_META = ["case_id", "revealed", "notes", "updated"]


def root(core) -> Path:
    r = Path(core.OUT_DIR).parent / "reviews"
    r.mkdir(parents=True, exist_ok=True)
    return r


# ---- the checklist --------------------------------------------------------------------------------------------------
RENAMED = {  # wording changes to built-in questions, applied to an existing checklist (same id, so answers carry over)
    "Is this a real movement off the ball (not tracking jitter, not just following the team)?":
        "Is this a real movement (not tracking jitter, not just following the team)?",
    # review set 11 on: each case is one runner and one pulled defender
    "Were the defenders the model marks as pulled really pulled by this movement?": "Was the marked defender really pulled by this movement?",
    "Is the marked space (the contours) the space that actually opened?": "Is the marked space (the contours) the space his pull actually opened?",
}


def questions(core) -> list[dict]:
    p = root(core) / "questions.json"
    if not p.exists():
        p.write_text(json.dumps(DEFAULT_QUESTIONS, indent=1), encoding="utf-8")
    qs = json.loads(p.read_text(encoding="utf-8"))
    if not any("applies" in q for q in qs):         # checklist 1: switch to checklist 2 once, and start a fresh history
        old = {q["id"] for q in qs}
        custom = [dict(q, stage="revealed", applies="all") for q in qs
                  if q["id"] not in old & {"movement_real", "defender_pulled", "space_opened", "data_issue",
                                           "dragged_correct", "missed_defender", "space_correct",
                                           "suggestion_sensible", "contested_correct"}]
        qs = DEFAULT_QUESTIONS + custom
        save_questions(core, qs)
        reset_history(core)
    changed = False
    for q in qs:                                    # the plural wording (every credited defender shown)
        if _REWORDED.get(q.get("text")) == q["id"]:
            q["text"] = next(d["text"] for d in DEFAULT_QUESTIONS if d["id"] == q["id"])
            changed = True
        if q["id"] == "missed_defender" and q.get("applies") != "all":   # asked on every case again
            q.update(next(d for d in DEFAULT_QUESTIONS if d["id"] == "missed_defender"))
            changed = True
    if changed:
        save_questions(core, qs)
    if any(q["text"] in RENAMED for q in qs):
        for q in qs:
            q["text"] = RENAMED.get(q["text"], q["text"])
        save_questions(core, qs)
    return qs


def save_questions(core, qs: list[dict]):
    (root(core) / "questions.json").write_text(json.dumps(qs, indent=1), encoding="utf-8")


def add_question(core, text: str, applies: str = "all") -> str:
    qs = questions(core)
    base = "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")[:28] or "question"
    qid, n = base, 2
    while any(q["id"] == qid for q in qs):
        qid, n = f"{base}_{n}", n + 1
    qs.append(dict(id=qid, stage="revealed", applies=applies if applies in ("credited", "uncredited") else "all",
                   compare=None, text=text.strip()))
    save_questions(core, qs)
    return qid


def credited(case) -> bool:
    """Whether the model marks a pulled defender in this case (the questions about the pull apply)."""
    n = case.get("n_dragged") if hasattr(case, "get") else None
    did = case.get("defender_id") if hasattr(case, "get") else None
    if did is not None and pd.notna(did) and str(did) != "":
        return int(float(did)) > 0
    return n is not None and pd.notna(n) and int(n) > 0


def applies(q: dict, case) -> bool:
    a = q.get("applies", "all")
    return a == "all" or (a == "credited") == credited(case)


def delete_question(core, qid: str):
    """Remove a question from the checklist. Answers already given stay in each answers.csv (nothing is lost)."""
    save_questions(core, [q for q in questions(core) if q["id"] != qid])


# ---- review sets ----------------------------------------------------------------------------------------------------
def reset_history(core, since: str | None = None):
    """Forget which plays were reviewed: new sets may draw any moment again. Earlier sets and their answers are kept;
    only sets drawn after this are checked for repeats. (Done once on the switch to checklist 2.)"""
    (root(core) / "fresh_since.txt").write_text(since or time.strftime("review_%Y-%m-%d_%H%M%S"), encoding="utf-8")


def fresh_since(core) -> str:
    p = root(core) / "fresh_since.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


def list_sets(core) -> list[str]:
    return sorted((p.name for p in root(core).iterdir() if (p / "cases.csv").exists()), reverse=True)


def new_set(core, n: int = 30, seed: int | None = None, name: str | None = None, clock=None,
            settled: float | None = 3.0, fresh_only: bool = True, team_plays=None, team_share: float = 0.2,
            include_uncredited: bool = False, per_defender: bool | None = None) -> str:
    """Draw a fresh sample across every loaded match. By default every case is something the model credits with
    space, so it has contours to judge: individual movements (the most space, then random ones) and, if
    `team_plays(match_id)` is given, about `team_share` team plays. With `include_uncredited`, it also draws movements
    the model did NOT credit and some with poor tracking (to measure what it misses; those have no contours).
    Set-piece restarts are left out, and so is unsettled possession (a team spell on the ball shorter than `settled`
    seconds; None keeps it). With `fresh_only`, anything already in an earlier set is skipped, so sets can be pooled.
    When a group runs short, the others fill the gap. `clock(match_id, frame)` labels each case."""
    R = core.RUNS
    R = R[R.kind.isin(["off_ball", "carry"])]
    if getattr(core, "STAND_OUT_ONLY", False) and "abnormal" in R:   # not a run: moves with his team (set 15)
        R = R[R.abnormal.fillna(True).astype(bool)]
    from . import loader
    R = R[loader.long_enough(R)]                   # too short to judge: start, peak and pass together (sets 13, 16)
    for col in ("set_piece", "corner"):            # no set-piece restarts
        if col in R:
            R = R[~R[col].fillna(False).astype(bool)]
            break
    if settled and "poss_spell_s" in R:            # only settled possession (unknown spells kept)
        R = R[~(R.poss_spell_s < settled)]
    seen = set()
    taken = _Taken(getattr(core, "FPS", 10))       # moments already used, in this set and (fresh_only) earlier ones
    if fresh_only:                                 # never re-draw a moment from an earlier set
        since = fresh_since(core)
        for old in list_sets(core):
            if since and old < since:                # reviewed before the history was reset
                continue
            c = pd.read_csv(root(core) / old / "cases.csv")
            seen |= set(zip(c.match_id.astype(int), c.player_id.astype(int), c.frame_start.astype(int)))
            if "frame_end" in c:
                for m, f0, f1 in zip(c.match_id, c.frame_start, c.frame_end):
                    taken.add(m, f0, f1)
        if seen:
            key = list(zip(R.match_id.astype(int), R.player_id.astype(int), R.frame_start.astype(int)))
            R = R[[k not in seen for k in key]]
    rng = np.random.default_rng(seed if seed is not None else int(time.time()))
    det = R.runner_detected.fillna(1) if "runner_detected" in R else pd.Series(1.0, index=R.index)
    good, poor = R[det >= 0.5], R[det < 0.5]
    credited = good[(good.n_dragged > 0) & (good.created_opp_half > MIN_SPACE)]
    pools = {"top": credited.sort_values("created_opp_half", ascending=False).groupby("player_id").head(1).head(200),
             "random credited": credited, "random not credited": good[good.n_dragged == 0], "low data quality": poor}
    strata = STRATA if include_uncredited else [("top", 0.35), ("random credited", 0.65)]

    # team plays (only ones with space, so they have contours)
    TP = pd.DataFrame()
    n_team = int(round(n * team_share)) if team_plays is not None else 0
    if n_team:
        parts = []
        for mid in sorted(R.match_id.unique()):
            T = team_plays(int(mid))
            if len(T):
                parts.append(T.assign(match_id=int(mid), team_k=T.index))
        if parts:
            TP = pd.concat(parts, ignore_index=True)
            TP = TP[TP.space > MIN_SPACE]
            if seen:
                TP = TP[[(int(m), -1, int(f)) not in seen for m, f in zip(TP.match_id, TP.frame_start)]]
    n_team = min(n_team, len(TP))
    n_ind = n - n_team

    picked, used = [], set()
    for label, share in strata:
        k = max(1, int(round(n_ind * share)))
        pool = pools[label].drop(index=list(used), errors="ignore")
        if label == "top":
            take = _draw(pool.head(min(len(pool), k * 3)), k, taken, rng)
        else:
            take = _draw(pool, k, taken, rng)
        used |= set(take.index)
        picked.append(take.assign(stratum=label))
    S = pd.concat(picked)
    short = n_ind - len(S)
    if short > 0:                                   # a group ran short: fill from credited movements left over
        rest = credited.drop(index=list(used), errors="ignore")
        if len(rest):
            S = pd.concat([S, _draw(rest, short, taken, rng).assign(stratum="random credited")])
    S = S.head(n_ind)
    names = core.mins["name"] if "name" in core.mins else pd.Series(dtype=str)
    rows = pd.DataFrame({
        "run_index": S.index, "match_id": S.match_id.values, "team_id": S.team_id.values,
        "player_id": S.player_id.values, "player": [names.get(p, str(p)) for p in S.player_id],
        "kind": S.kind.values, "frame_start": S.frame_start.values, "frame_end": S.frame_end.values,
        "stratum": S.stratum.values, "n_dragged": S.n_dragged.values,
        "created_opp_half": S.created_opp_half.fillna(0).values,
        "runner_detected": (S.runner_detected.values if "runner_detected" in S else np.nan)})
    if per_defender is None:
        per_defender = PER_DEFENDER
    if not per_defender and "dragged_ids" in S:      # every credited defender, named in the reveal text
        rows["defenders"] = [", ".join(names.get(int(d), str(d)) for d in
                                       (dr if isinstance(dr, (list, tuple, np.ndarray)) else []))
                             for dr in S.dragged_ids]
    if per_defender:
        # One runner and one pulled defender per case (review set 10): a movement that pulled several defenders
        # becomes a case about one of them, picked at random; the dashboard shows that pull and the space it opened
        # alone. Movements the model didn't credit have no defender to mark.
        picks = []
        for dr in S.dragged_ids if "dragged_ids" in S else [[]] * len(S):
            ids = [int(d) for d in (dr if isinstance(dr, (list, tuple, np.ndarray)) else [])]
            ids = [d for d in ids if (core.mins.role.get(d) if "role" in core.mins else None) != "GK"] or ids
            picks.append(int(rng.choice(ids)) if ids else -1)
        rows["defender_id"] = picks
        rows["defender"] = [names.get(d, str(d)) if d > 0 else "" for d in picks]
    if n_team:
        TP = TP.sort_values("space", ascending=False)
        top_k = int(round(n_team * 0.35))
        tk = TP.head(max(top_k * 3, top_k))
        t1 = _draw(tk, top_k, taken, rng) if top_k and len(tk) else tk.iloc[0:0]
        rest = TP.drop(index=t1.index)
        t2 = _draw(rest, n_team - len(t1), taken, rng)
        TT = pd.concat([t1.assign(stratum="team play, top"), t2.assign(stratum="team play, random")])
        drag = core.RUNS.n_dragged
        rows = pd.concat([rows, pd.DataFrame({
            "run_index": -1, "match_id": TT.match_id.values, "team_id": TT.team_id.values, "player_id": -1,
            "player": [f"Team play ({int(m)} movements)" for m in TT.n_moves],
            "kind": "team play", "frame_start": TT.frame_start.values, "frame_end": TT.frame_end.values,
            "stratum": TT.stratum.values,
            "n_dragged": [int(drag.reindex(list(mm)).fillna(0).sum()) for mm in TT.members],
            "created_opp_half": TT.space.values, "runner_detected": np.nan})], ignore_index=True)
    # grouped by match (so moving between cases rarely reloads tracking), shuffled within each match
    rows = rows.iloc[rng.permutation(len(rows))]
    rows = rows.iloc[np.argsort(rows.match_id.to_numpy(), kind="stable")].reset_index(drop=True)
    clock = clock or event_clock(core)
    rows.insert(0, "case_id", [f"R{k + 1:02d}" for k in range(len(rows))])
    rows.insert(5, "team", [core.team_names.get(int(t), "") for t in rows.team_id])
    rows.insert(9, "clock", [clock(m, f) for m, f in zip(rows.match_id, rows.frame_start)])
    rows["pipeline_version"] = getattr(core, "PIPELINE_VERSION", "")      # which model the reveal showed
    name = name or time.strftime("review_%Y-%m-%d_%H%M%S")
    d = root(core) / name
    d.mkdir(parents=True, exist_ok=True)
    rows.to_csv(d / "cases.csv", index=False)
    pd.DataFrame({"case_id": rows.case_id, "revealed": False, "notes": "", "updated": ""}).to_csv(
        d / "answers.csv", index=False)
    return name


def event_clock(core):
    """A match-clock labeller that doesn't load full tracking (fast). Each period's first frame comes from the cached
    tracking's frame index (exactly the dashboard's clock), or from SkillCorner's event times if there is no cache."""
    starts = {}

    def period_starts(mid):
        cache = Path(core.CACHE_DIR) / f"{int(mid)}_tracking.npz"
        if mid not in starts and cache.exists():          # the dashboard's own clock: first tracked frame per period
            z = np.load(cache, allow_pickle=True)
            fr, per = z["frames"], z["period"]
            starts[mid] = {int(q): int(fr[per == q].min()) for q in np.unique(per)}
        if mid not in starts:
            ev = core.load_events(int(mid))
            t = ev.time_start.astype(str).str.split(":", expand=True).astype(float)
            secs = t[0] * 60 + t[1] - np.where(ev.period == 2, 45 * 60, 0)
            starts[mid] = (ev.frame_start - secs * core.FPS).groupby(ev.period).median().round().to_dict()
        return starts[mid]

    def clock(mid, frame):
        st = period_starts(int(mid))
        p = max((q for q, f0 in st.items() if frame >= f0), default=1)
        secs = (frame - st.get(p, frame)) / core.FPS + (45 * 60 if p == 2 else 0)
        return f"{int(secs // 60):02d}:{int(secs % 60):02d}"
    return clock


def model_call(case) -> str:
    """What the model decided for a case, shown when it is revealed (so an empty pitch isn't mistaken for a bug)."""
    n = int(case.n_dragged) if pd.notna(case.n_dragged) else 0
    did = case.get("defender_id") if hasattr(case, "get") else None
    if did is not None and pd.notna(did) and int(did) > 0 and n > 0:
        who = str(case.get("defender") or "this defender")
        others = f" (one of the {n} defenders it pulled; the others aren't shown)" if n > 1 else ""
        return (f"The model credits this movement with pulling **{who}**{others}. The circle, the line and the contours "
                "show his pull alone and the space it opened; the suggestion is the best runner into that space.")
    sp = float(case.created_opp_half) if pd.notna(case.created_opp_half) else 0.0
    who = case.get("defenders") if hasattr(case, "get") else None
    named = f" ({who})" if isinstance(who, str) and who else ""
    if n == 0:
        return ("The model doesn't credit this movement with pulling a defender **out of position**, so there is no "
                "space or suggestion to show.")
    if sp <= MIN_SPACE:
        return (f"The model credits **{n} pulled defender{'s' if n > 1 else ''}**, but **no usable space** in the "
                "opponent's half, so there are no contours or suggestion.")
    return (f"The model credits **{n} pulled defender{'s' if n > 1 else ''}**{named} and **{sp:.3f} xT·m²** of space in "
            "the opponent's half (contours, pulled-defender circles and the suggestion are on the pitch). xT·m² = "
            "square meters of space opened, each counted by its xThreat: "
            f"{sp:.3f} is like about {sp / 0.01:,.1f} m² at a midfield value (xT 0.01) or {sp / 0.1:,.2f} m² near the "
            "edge of the box (xT 0.1).")


def cases(core, name: str) -> pd.DataFrame:
    return pd.read_csv(root(core) / name / "cases.csv")


def run_index(core, case: pd.Series) -> int | None:
    """The movement behind a case, found again by match, player, kind and start frame (survives a rescore)."""
    R = core.RUNS
    m = R[(R.match_id == case.match_id) & (R.player_id == case.player_id) & (R.kind == case.kind)]
    if not len(m):
        return None
    k = (m.frame_start - case.frame_start).abs().idxmin()
    return int(k) if abs(int(m.at[k, "frame_start"]) - int(case.frame_start)) <= 10 else None


def answers(core, name: str) -> pd.DataFrame:
    a = pd.read_csv(root(core) / name / "answers.csv", dtype=str).fillna("")
    for q in questions(core):
        if q["id"] not in a:
            a[q["id"]] = ""                       # a question added after the set was drawn: a new empty column
    return a.set_index("case_id")


def save_answers(core, name: str, case_id: str, values: dict):
    a = answers(core, name)
    for k, v in values.items():
        if k not in a:
            a[k] = ""
        a.at[case_id, k] = "" if v is None else str(v)
    a.at[case_id, "updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    a.reset_index().to_csv(root(core) / name / "answers.csv", index=False)


def status(core, name: str, a: pd.DataFrame | None = None) -> dict:
    """Per case: "done" (every question that applies to it answered), "blind" (some answered) or ""."""
    a = answers(core, name) if a is None else a
    C = cases(core, name).set_index("case_id")
    qs = questions(core)
    out = {}
    for cid, r in a.iterrows():
        case = C.loc[cid] if cid in C.index else pd.Series(dtype=object)
        need = [q["id"] for q in qs if applies(q, case)]
        got = [str(r.get(q, "")) != "" for q in need]
        out[cid] = "done" if need and all(got) else ("blind" if any(got) else "")
    return out


# ---- the tally ------------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, max(c - h, 0.0), min(c + h, 1.0)


def errors_md(A, C, cred, pct) -> list[str]:
    """Checklist 2: the model's false positives and false negatives, overall and for the random draws alone (the ones
    whose rates describe the whole pool; "top" cases are picked for their space)."""
    yn = lambda col: (A[col].astype(str).str.strip().str.lower().str[:1] if col in A  # noqa: E731
                      else pd.Series("", index=A.index))
    strat = C.stratum.reindex(A.index).fillna("")
    rows = [
        ("False positive: marked defender wasn't really pulled", "pull_real", "n", cred),
        ("Wrong attacker: pulled, but by someone else", "dragged_correct", "n", cred & yn("pull_real").ne("n")),
        ("False positive: credited movement isn't a real run", "run_real", "n", cred),
        ("False negative: uncredited movement did pull a defender", "missed_defender", "y", ~cred),
        ("Partial miss: credited movement pulled another defender too", "missed_defender", "y", cred),
    ]
    if not any(c in A for _, c, _, _ in rows):
        return []
    out = ["", "## False positives and false negatives", "",
           "| error | all cases | rate | 95% interval | random draws only | rate |", "|---|---|---|---|---|---|"]
    for label, col, bad, mask in rows:
        s = yn(col)[mask.reindex(A.index).fillna(False).astype(bool)]
        s = s[s.isin(["y", "n"])]
        r = s[strat.reindex(s.index).str.startswith("random")]
        p, lo, hi = wilson(int((s == bad).sum()), len(s))
        pr = wilson(int((r == bad).sum()), len(r))[0]
        out.append(f"| {label} | {int((s == bad).sum())} of {len(s)} | {pct(p)} | {pct(lo)}–{pct(hi)} | "
                   f"{int((r == bad).sum())} of {len(r)} | {pct(pr)} |")
    return out


def tally(core, name: str) -> tuple[pd.DataFrame, str]:
    """Yes-rates with 95% intervals for every question ("u" left out), and for blind questions that have a model
    counterpart, how often the reviewer's blind answer agrees with the model (plus its hits and false alarms).
    Writes summary.md and results.csv in the set's folder and returns (table, markdown)."""
    C = cases(core, name).set_index("case_id")
    A = answers(core, name)
    rows = []
    cred = pd.Series({cid: credited(C.loc[cid]) for cid in A.index if cid in C.index}, dtype=bool)
    for q in questions(core):
        s = A[q["id"]].astype(str).str.strip().str.lower().str[:1] if q["id"] in A else pd.Series(dtype=str)
        s = s[s.isin(["y", "n"])]
        if q.get("applies", "all") != "all":         # only the cases it is asked for
            s = s[s.index.map(lambda c: bool(cred.get(c, False)) == (q["applies"] == "credited"))]
        p, lo, hi = wilson(int((s == "y").sum()), len(s))
        row = dict(question=q["text"], id=q["id"], stage=q["stage"], answered=len(s), yes=p, ci_low=lo, ci_high=hi)
        if q.get("compare") in COMPARE and len(s):
            lab, f = COMPARE[q["compare"]]
            model = f(C.loc[s.index]).astype(bool)
            saw = s == "y"
            ag = wilson(int((model == saw).sum()), len(s))
            hit = wilson(int((model & saw).sum()), int(saw.sum()))      # of the ones the reviewer saw, the model caught
            fa = wilson(int((model & ~saw).sum()), int(model.sum()))    # of the ones the model credits, the reviewer didn't see
            row.update(agreement=ag[0], agree_low=ag[1], agree_high=ag[2], model_catches=hit[0],
                       model_false_alarms=fa[0], compared_with=lab)
        rows.append(row)
    T = pd.DataFrame(rows)
    n_cases, n_done = len(A), sum(v == "done" for v in status(core, name, A).values())
    pct = lambda v: "–" if pd.isna(v) else f"{v:.1%}"  # noqa: E731
    md = [f"# Review: {name}", "",
          f"{n_cases} cases ({', '.join(f'{k} {v}' for k, v in C.stratum.value_counts().items())}); "
          f"{n_done} fully answered. Rates leave out \"unsure\"; 95% intervals in brackets.", "",
          "| question | answered | yes | 95% interval |", "|---|---|---|---|"]
    for r in T.itertuples():
        md.append(f"| {r.question} | {r.answered} | {pct(r.yes)} | {pct(r.ci_low)}–{pct(r.ci_high)} |")
    comp = T[T.get("agreement", pd.Series(dtype=float)).notna()] if "agreement" in T else T.iloc[0:0]
    if len(comp):
        md += ["", "## Blind answers against the model", "",
               "| question | agreement | 95% interval | model catches what the reviewer saw | model credits what the reviewer didn't |",
               "|---|---|---|---|---|"]
        for r in comp.itertuples():
            md.append(f"| {r.question} | {pct(r.agreement)} | {pct(r.agree_low)}–{pct(r.agree_high)} | "
                      f"{pct(r.model_catches)} | {pct(r.model_false_alarms)} |")
    md += errors_md(A, C, cred, pct)
    text = "\n".join(md)
    d = root(core) / name
    (d / "summary.md").write_text(text, encoding="utf-8")
    T.to_csv(d / "results.csv", index=False)
    return T, text
