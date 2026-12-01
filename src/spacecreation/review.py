"""Blind review: samples of movements to judge by eye in the dashboard, the checklist, the answers and the tally.

Everything lives in data/reviews/ (data/quick/reviews/ in quick mode):

    questions.json          the checklist, shared by every review set (add or delete questions from the dashboard)
    <set>/cases.csv         one review set: the sampled movements, with the model's own answers (never shown blind)
    <set>/answers.csv       your answers, one row per case, one column per question (+ revealed, notes, updated)
    <set>/summary.md        the tally, written each time you press "Update results"

A new set can be drawn at any time; older sets are kept. Answers are "y", "n" or "u" (unsure; left out of the rates).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_QUESTIONS = [
    # stage "blind": answered from the plain play, before the model is shown. "compare" names the model's own answer
    # for the same question, so blind answers can be scored against it.
    dict(id="movement_real", stage="blind", compare=None,
         text="Is this a real movement off the ball (not tracking jitter, not just following the team)?"),
    dict(id="defender_pulled", stage="blind", compare="pulled",
         text="Did this movement pull a defender away from where he would have been?"),
    dict(id="space_opened", stage="blind", compare="space",
         text="Did it open space in the opponent's half that a teammate could use?"),
    dict(id="data_issue", stage="blind", compare=None,
         text="Does the tracking look wrong (a missing, frozen or ghost player)?"),
    # stage "revealed": answered with the model on screen
    dict(id="dragged_correct", stage="revealed", compare=None,
         text="Were the defenders the model marks as pulled really pulled by this movement?"),
    dict(id="missed_defender", stage="revealed", compare=None,
         text="Did the model miss a defender who was pulled?"),
    dict(id="space_correct", stage="revealed", compare=None,
         text="Is the marked space (the contours) the space that actually opened?"),
    dict(id="suggestion_sensible", stage="revealed", compare=None,
         text="Is the suggested teammate (the star) a sensible runner into that space?"),
    dict(id="contested_correct", stage="revealed", compare=None,
         text="Is the open / contested call on the suggestion right?"),
]
COMPARE = {  # the model's answer for blind questions that can be checked against it
    "pulled": ("Model credits a pulled defender", lambda c: c.n_dragged > 0),
    "space": ("Model credits space in the opponent's half", lambda c: c.created_opp_half > 0),
}
STRATA = [("top", 0.3), ("random credited", 0.4), ("random not credited", 0.2), ("low data quality", 0.1)]
ANSWER_META = ["case_id", "revealed", "notes", "updated"]


def root(core) -> Path:
    r = Path(core.OUT_DIR).parent / "reviews"
    r.mkdir(parents=True, exist_ok=True)
    return r


# ---- the checklist --------------------------------------------------------------------------------------------------
def questions(core) -> list[dict]:
    p = root(core) / "questions.json"
    if not p.exists():
        p.write_text(json.dumps(DEFAULT_QUESTIONS, indent=1), encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


def save_questions(core, qs: list[dict]):
    (root(core) / "questions.json").write_text(json.dumps(qs, indent=1), encoding="utf-8")


def add_question(core, text: str, stage: str = "revealed") -> str:
    qs = questions(core)
    base = "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")[:28] or "question"
    qid, n = base, 2
    while any(q["id"] == qid for q in qs):
        qid, n = f"{base}_{n}", n + 1
    qs.append(dict(id=qid, stage="blind" if stage == "blind" else "revealed", compare=None, text=text.strip()))
    save_questions(core, qs)
    return qid


def delete_question(core, qid: str):
    """Remove a question from the checklist. Answers already given stay in each answers.csv (nothing is lost)."""
    save_questions(core, [q for q in questions(core) if q["id"] != qid])


# ---- review sets ----------------------------------------------------------------------------------------------------
def list_sets(core) -> list[str]:
    return sorted((p.name for p in root(core).iterdir() if (p / "cases.csv").exists()), reverse=True)


def new_set(core, n: int = 30, seed: int | None = None, name: str | None = None, clock=None) -> str:
    """Draw a fresh sample across every loaded match: the movements with the most space, random credited ones,
    random ones the model did NOT credit (to catch misses) and some with poor tracking. Shuffled, so nothing about
    the order gives the model's answer away. Corner-kick deliveries are left out. `clock(match_id, frame)` labels
    each case with its match clock."""
    R = core.RUNS
    R = R[R.kind.isin(["off_ball", "carry"])]
    if "corner" in R:
        R = R[~R.corner.astype(bool)]
    rng = np.random.default_rng(seed if seed is not None else int(time.time()))
    det = R.runner_detected.fillna(1) if "runner_detected" in R else pd.Series(1.0, index=R.index)
    good, poor = R[det >= 0.5], R[det < 0.5]
    credited = good[(good.n_dragged > 0) & (good.created_opp_half > 0)]
    pools = {"top": credited.sort_values("created_opp_half", ascending=False).groupby("player_id").head(1).head(200),
             "random credited": credited, "random not credited": good[good.n_dragged == 0], "low data quality": poor}
    picked, used = [], set()
    for label, share in STRATA:
        k = max(1, int(round(n * share)))
        pool = pools[label].drop(index=list(used), errors="ignore")
        if label == "top":
            take = pool.head(min(len(pool), k * 3))
            take = take.loc[rng.choice(take.index, min(k, len(take)), replace=False)] if len(take) else take
        else:
            take = pool.loc[rng.choice(pool.index, min(k, len(pool)), replace=False)] if len(pool) else pool
        used |= set(take.index)
        picked.append(take.assign(stratum=label))
    S = pd.concat(picked).head(n)
    S = S.loc[rng.permutation(S.index)]
    names = core.mins["name"] if "name" in core.mins else pd.Series(dtype=str)
    cases = pd.DataFrame({
        "case_id": [f"R{k + 1:02d}" for k in range(len(S))],
        "run_index": S.index, "match_id": S.match_id.values, "player_id": S.player_id.values,
        "player": [names.get(p, str(p)) for p in S.player_id],
        "team": [core.team_names.get(int(t), "") for t in S.team_id],
        "kind": S.kind.values, "frame_start": S.frame_start.values, "frame_end": S.frame_end.values,
        "clock": [clock(m, f) if clock else "" for m, f in zip(S.match_id, S.frame_start)],
        # the model's own answers (never shown before the reveal)
        "stratum": S.stratum.values, "n_dragged": S.n_dragged.values,
        "created_opp_half": S.created_opp_half.fillna(0).values,
        "runner_detected": (S.runner_detected.values if "runner_detected" in S else np.nan)})
    name = name or time.strftime("review_%Y-%m-%d_%H%M%S")
    d = root(core) / name
    d.mkdir(parents=True, exist_ok=True)
    cases.to_csv(d / "cases.csv", index=False)
    pd.DataFrame({"case_id": cases.case_id, "revealed": False, "notes": "", "updated": ""}).to_csv(
        d / "answers.csv", index=False)
    return name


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
    """Per case: "done" (every question answered), "blind" (blind questions answered) or ""."""
    a = answers(core, name) if a is None else a
    qs = questions(core)
    blind = [q["id"] for q in qs if q["stage"] == "blind"]
    rest = [q["id"] for q in qs if q["stage"] != "blind"]
    out = {}
    for cid, r in a.iterrows():
        b = all(str(r.get(q, "")) != "" for q in blind)
        out[cid] = "done" if b and all(str(r.get(q, "")) != "" for q in rest) else ("blind" if b else "")
    return out


# ---- the tally ------------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, c - h, c + h


def tally(core, name: str) -> tuple[pd.DataFrame, str]:
    """Yes-rates with 95% intervals for every question ("u" left out), and for blind questions that have a model
    counterpart, how often your blind answer agrees with the model (plus its hits and false alarms).
    Writes summary.md and results.csv in the set's folder and returns (table, markdown)."""
    C = cases(core, name).set_index("case_id")
    A = answers(core, name)
    rows = []
    for q in questions(core):
        s = A[q["id"]].astype(str).str.strip().str.lower().str[:1] if q["id"] in A else pd.Series(dtype=str)
        s = s[s.isin(["y", "n"])]
        p, lo, hi = wilson(int((s == "y").sum()), len(s))
        row = dict(question=q["text"], id=q["id"], stage=q["stage"], answered=len(s), yes=p, ci_low=lo, ci_high=hi)
        if q.get("compare") in COMPARE and len(s):
            lab, f = COMPARE[q["compare"]]
            model = f(C.loc[s.index]).astype(bool)
            you = s == "y"
            ag = wilson(int((model == you).sum()), len(s))
            hit = wilson(int((model & you).sum()), int(you.sum()))      # of the ones you saw, the model caught
            fa = wilson(int((model & ~you).sum()), int(model.sum()))    # of the ones the model credits, you didn't see
            row.update(agreement=ag[0], agree_low=ag[1], agree_high=ag[2], model_catches=hit[0],
                       model_false_alarms=fa[0], compared_with=lab)
        rows.append(row)
    T = pd.DataFrame(rows)
    n_cases, n_done = len(A), sum(v == "done" for v in status(core, name, A).values())
    pct = lambda v: "–" if pd.isna(v) else f"{v:.0%}"  # noqa: E731
    md = [f"# Blind review: {name}", "",
          f"{n_cases} cases ({', '.join(f'{k} {v}' for k, v in C.stratum.value_counts().items())}); "
          f"{n_done} fully answered. Rates leave out \"unsure\"; 95% intervals in brackets.", "",
          "| question | answered | yes | 95% interval |", "|---|---|---|---|"]
    for r in T.itertuples():
        md.append(f"| {r.question} | {r.answered} | {pct(r.yes)} | {pct(r.ci_low)}–{pct(r.ci_high)} |")
    comp = T[T.get("agreement", pd.Series(dtype=float)).notna()] if "agreement" in T else T.iloc[0:0]
    if len(comp):
        md += ["", "## Blind answers against the model", "",
               "| question | agreement | 95% interval | model catches what you saw | model credits what you didn't |",
               "|---|---|---|---|---|"]
        for r in comp.itertuples():
            md.append(f"| {r.question} | {pct(r.agreement)} | {pct(r.agree_low)}–{pct(r.agree_high)} | "
                      f"{pct(r.model_catches)} | {pct(r.model_false_alarms)} |")
    text = "\n".join(md)
    d = root(core) / name
    (d / "summary.md").write_text(text, encoding="utf-8")
    T.to_csv(d / "results.csv", index=False)
    return T, text
