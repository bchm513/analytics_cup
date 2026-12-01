# Developer guide

The full working guide to the project: structure, setup, every notebook section, the dashboard, settings and caching,
the tuning loop, and troubleshooting. The submission write-up is the top-level `README.md`.

---

## What's in the project

```
analytics-cup-football/
├── notebooks/
│   ├── space_creation.ipynb   definitions and pipeline: everything the dashboard needs (run first)
│   ├── space_analysis.ipynb   analysis on top of the defined spaces (reads saved results)
│   ├── run_comparison.ipynb   SkillCorner's runs vs our space-creator movements
│   ├── defending.ipynb        the defender's side: who gets pulled, who covers, where space is conceded
│   └── space_zones.ipynb      where space opens (5 lanes × 3 depths): teams, defenses and players by zone
├── src/spacecreation/
│   ├── core.py                analysis code, generated from space_creation.ipynb (don't edit by hand)
│   ├── loader.py              loads the notebook's cached outputs into core
│   └── api.py                 small public API: load, movements, top_space_creators, score_movement
├── app/
│   ├── dashboard.py           the interactive dashboard (Dash + Plotly)
│   └── assets/                drawing and playback in the browser (space.js) and styling (style.css)
├── scripts/
│   ├── get_data.py            downloads the competition data (SkillCorner open data, optional pose)
│   ├── run_all.py             runs everything in order (--quick: the two pose matches in ~15 min)
│   ├── extract_core.py        regenerates src/spacecreation/core.py from the notebook
│   └── tidy_in_place.py       moves anything outside the clean project into _archive/ (dry run first)
├── data/
│   ├── opendata/              SkillCorner open-data repo (cloned; not committed)
│   ├── cache/                 parsed tracking, expected-position baseline, pose (not committed)
│   └── outputs/               per-match results, runs_enriched.pkl, passes.csv, tables (not committed)
├── figures/                   generated figures (case studies, review, validation, run comparison; not committed)
├── docs/
│   ├── DEVELOPER_GUIDE.md     this file
│   └── img/                   the two README figures
├── examples/quickstart.py     using the API: top creators, rescoring a movement
├── tests/                     unit tests (pytest) and a smoke test on saved results
├── pyproject.toml             installable package (pip install -e .)
├── README.md                  the submission write-up
├── requirements.txt
└── LICENSE.md
```

---

## Setup (once)

### 1. Data

From the project folder (needs git with [Git LFS](https://git-lfs.com)):

```
python scripts/get_data.py --pose
```

This clones SkillCorner's open data into `data/opendata`, pulls the tracking files with Git LFS, and (with `--pose`)
downloads the two body-pose matches from Hugging Face. Each `matches/<id>/<id>_tracking_extrapolated.jsonl` should be
around 100 MB; a file of about 130 bytes is only an LFS pointer, and the script tells you if any are left. Without the
pose files the analysis notebook falls back to the 12-second sample.

### 2. Environment

Use the Anaconda environment (Anaconda Prompt, or select the `anaconda3` interpreter in VS Code). Anaconda already has
numpy, pandas, scipy, scikit-learn, matplotlib and Jupyter, so install **only** what's missing, by name:

```
pip install dash plotly huggingface_hub
```

> **Don't run `pip install -r requirements.txt` in Anaconda, and never upgrade numpy, scipy, scikit-learn or
> matplotlib with pip there.** Pip replaces Anaconda's builds; a numpy 2.x upgrade breaks scipy and scikit-learn
> ("A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x"). `requirements.txt` is only for a fresh
> virtual environment (below).

**Before any `pip install`:** close everything that runs Python (the dashboard, VS Code, Jupyter, other Anaconda
Prompts). Windows locks files that are in use, and an install that fails halfway (`WinError 32 ... being used by
another process`) can leave packages half-replaced.

**Check the environment** (should print `ok` and a numpy version starting with 1):

```
python -c "import numpy, scipy, sklearn, matplotlib, dash; print('ok', numpy.__version__)"
```

**Fresh virtual environment instead of Anaconda** (e.g. a clean test before submission):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The versions there are pinned (numpy below 2) so they work together.

---

## Running it

**Everything in one command** (from the project folder):

```
python scripts\run_all.py --quick     # two pose matches, separate folders (data/quick), ~15 min, opens the dashboard
python scripts\run_all.py             # all matches: scoring, validation, comparison, defending, zones (several hours)
python scripts\run_all.py --skip-analysis   # all matches, scoring only, then the dashboard
```

Quick mode (`SPACECREATION_QUICK=1`, set by `--quick`) keeps its own cache, results and figures under `data/quick`
and `figures/quick`, so it never touches a full run; view it with `python app\dashboard.py --quick`. Executed
copies of the notebooks go to `data\executed` (or `data\quick\executed`); the notebooks in the repo stay clean.

**Or step by step:**

From the Anaconda Prompt, in the project folder (keep the quotes; the path has spaces):

```
cd "C:\path\to\analytics-cup-football"
```

**1. Definitions notebook** (all the scoring; 30–45 min on a rescore, a few minutes when cached)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\space_creation.ipynb
```

**2. Sync the dashboard's code with the notebook**

```
python scripts\extract_core.py
```

**3. Analysis notebook** (reads saved results; nothing is recomputed)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\space_analysis.ipynb
```

**3b. Run comparison** (optional; scores every SkillCorner run with the same space model, cached match by match)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\run_comparison.ipynb
```

**3c. Defending** (seconds; reads saved results)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\defending.ipynb
```

**3d. Zones** (seconds; reads saved results)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\space_zones.ipynb
```

**4. Dashboard**

```
python app\dashboard.py
```

Open http://127.0.0.1:8050 and stop it with Ctrl+C. Options: `--port 8060`, `--root path\to\analytics-cup-football`.

Running cell by cell in VS Code or Jupyter (`jupyter lab`) works the same way, in this order. Add `--allow-errors` to
the nbconvert commands to keep going past a failing cell.

---

## The notebooks

**`space_creation.ipynb` (definitions)**

| Section | What it does |
|---|---|
| 1 | Settings and caching switches |
| 2–3 | Load matches, tracking and events; data audit (on-camera detection) |
| 4 | Value surface fitted on SkillCorner xThreat |
| 5 | Pitch control (Fernández & Bornn) |
| 6 | Expected positions: each role's offset from his team's block, given the ball and phase, fitted without the match being scored, never within 4 m of a teammate |
| 7 | Movements: off-ball runs (speed ≥ `RUN_MIN_SPEED`) and carries; keepers excluded |
| 8 | Space created: defenders pulled out of position by an *abnormal* movement (one that stands out from the team's own shift), whose deviation grows, whose spot isn't still held; never the keeper, never space behind the keeper |
| 9–11 | Occupier, feeder and space-behind-the-line metrics; the per-match pipeline |
| 12 | Taxonomy; saves `data/outputs/runs_enriched.pkl` |
| 13 | Shared helpers (definitions only): beneficiaries, scenes, team plays, lens overlap |

**`space_analysis.ipynb` (analysis on top)**

| Section | What it does |
|---|---|
| 1 | Setup and review settings (`REVIEW_NAME`, `REBUILD_REVIEW`) |
| 2 | Designed vs real space; what works against which defensive phase |
| 3 | Body orientation (pose) |
| 4 | Space created vs SkillCorner run xThreat: agreement vs pure decoys (`figures/xthreat/`) |
| 5 | Validation: does the ball go to the predicted runner, agreement with SkillCorner (passing options, runs, dangerous runs, line flags), pass and possession outcomes, expected-spot accuracy vs baselines, placebo moments, split-half stability, threshold sensitivity |
| 6 | Leaderboards and team comparison |
| 7 | Case studies, showcase and "more like this" (`figures/cases/`, `figures/showcase/`) |
| 8 | Blind review sample and scoring, with Cohen's kappa when a second reviewer fills `review_sheet_reviewer2.csv` |
| 9 | Validation scorecard (`data/outputs/validation_scorecard.csv` and `validation_scorecard_<version>.csv`, `figures/validation/scorecard.png`) and the per-movement checks the dashboard reads (`data/outputs/validation_runs.pkl`) |

The validation section's heavy pass (one scene per movement at its next pass, plus placebo and sensitivity reruns) is
cached in `data/outputs/validation_pass_<PIPELINE_VERSION>.pkl`; set `VAL_REBUILD = True` in Section 5.2 to redo it.

**`run_comparison.ipynb` (SkillCorner runs vs space-creator movements)**

| Section | What it does |
|---|---|
| 2 | Coverage: which SkillCorner runs our detector catches (by type, phase, speed, length) and why it misses the rest (the detector's rules replayed over SkillCorner's window) |
| 3 | Three groups (SkillCorner only, both, ours only) measured with the same tracking features; effect sizes |
| 4 | Space created by each group, with every SkillCorner run scored on its own window by the same model |
| 5 | Two depth-3 decision trees: what makes a movement create space, and what separates our space creators from SkillCorner's runs |
| 3.1–3.2 | Plain-language movement types for every group, and whether untagged movements are pieces of SkillCorner runs |
| 4 | Space created against a noise floor: random windows (and players standing still) scored by the same model |
| 6–7 | Top untagged examples to check in the dashboard, and the full write-up in `data/outputs/run_comparison/report.md` (tables as CSVs, figures in `figures/run_comparison/`) |

**`defending.ipynb` (the defender's side)**

| Section | What it does |
|---|---|
| 2 | Teams: defenders pulled per 30 min of opponent possession, share of pulls covered by a teammate, space conceded |
| 3 | Where space is conceded: center, half-spaces, wide (both sides folded); middle third of the defense's half, final third, penalty box |
| 4 | Which defenders are left exposed, by player (per 30 min defending) and by position |
| 5 | Which movement types pull defenders, how often they're covered, and which positions they expose |
| 6 | `data/outputs/defending/summary.md`, CSVs, figures in `figures/defending/` |

**`space_zones.ipynb` (where space opens)**

Each movement is placed where the **center of the space it opens** in the opponent's half lies: one of **5 lanes**
from the attacking team's point of view (left wing, left half-space, center, right half-space, right wing; edges at
9.16 m and 20.16 m from the middle, the penalty arc and the edge of the box) and one of **3 depths** (the middle third
of the defense's half, the final third outside the box, the penalty box). `loader.space_zones` does this when results
load, from each movement's saved value-weighted space map (measured at the end of the movement, when space is
scored): columns `space_x`, `space_y`, `space_lane`, `space_depth`, `space_where`, and `sp_<zone>`, which credits the
movement's whole `created_opp_half` to its zone. Nothing is rescored. A center of mass leans toward the middle of the
pitch when space opens on both sides, so center is the most common lane.

| Section | What it does |
|---|---|
| 2 | Teams: space created per 30 min with the ball by lane and depth, and an index against the league (1.0 = average) |
| 3 | Defenses: the same for space conceded per 30 min without the ball |
| 4 | Players: top 10 for wide, half-spaces, center, penalty box, final third or box (per 30 min; at least 90 min with the ball, 20 in quick mode) |
| 5 | Which movement types open space in which lane, and how much of it reaches the box |
| 6 | `data/outputs/zones/summary.md`, CSVs, heatmaps in `figures/zones/` |

**Using the code as a package**

```
pip install -e .            # or .[app,notebooks,dev] for everything
python examples\quickstart.py
pytest
```

`spacecreation.api` loads saved results (`load`), lists scored movements (`movements`), ranks players
(`top_space_creators`) and runs the full model on any window of play (`score_movement`).

---

## The dashboard

- **Team colors.** In each match the home team is red and the away team blue, and each keeps its color everywhere
  (list, legend, players, paths, pitch-control lines, pulled-defender circles), whether it is attacking or defending.
  The lists show clubs by a three-letter code (`CLUB_CODES` in `app/dashboard.py`).
- **Two tabs.** *Team plays* groups every movement by one team in the same moment of play (until the first pass);
  *Individual movements* lists runs and carries one by one. Pick a match (the two pose games are listed first), filter,
  and click any row.
- **Playback** runs in the browser: play, pause, step, scrub, speed, and jump to frame 0 / start / peak / prime / pass.
- **Usable space.** The main space layer shows space the movement opened *that a teammate can get to first*: strong
  teal lines, with the green star marking the best spot for the teammate who gains most. Faint teal lines show space
  that opened but nobody can reach in time (often decoy space). It comes from the same
  calculation that picks the green star (`find_beneficiary` returns the per-spot surface as `usable`).
- **Contours, not heat maps.** Every space layer is drawn as contour lines: usable space for teammates, prime
  space, designed space, a clicked attacker's "where I get first" area, and who controls the pitch (red lines where the home team controls it, blue where the away team
  does). A pulled defender is shown by a circle where he would have been without the movement (his
  expected spot), joined to where he is by a faint line. A legend under the pitch explains whatever is switched on. *Contour line strength* in the Layers panel thins or
  strengthens all of them; *Shade the space inside the contours* (on by default) tints the space so it stands out from
  the pitch, deeper where the lines are dense. Pitch control stays as lines only.
- **Layers:** who controls the pitch, space opened for teammates, where teammates should go (best suggestion; toggle to
  show all), where pulled defenders would have been (circles at their expected spots), lines from movers to the defenders they pull,
  prime space, designed space, vacated-spot cover, every defender's expected spot. Separate toggles for attacking
  players, defending players, ball and movement paths.
- **Who gets the star in team plays.** A mover is never suggested for space his own pull opened: one player opens
  the space, a teammate uses it. Movers who pulled nobody are judged on all of the space; a mover who pulled a defender
  is judged only on the space the other movers' pulls opened (`team_play_beneficiaries` and `team_created_without`).
  Center-backs and keepers are never suggested.
- **Suggestions point into the opened space.** The star's target must sit in the opened space: in the core
  (`SUGGEST_CORE_FRAC`, 25% of its peak) of a pocket of opened space. Space that is still contested counts at a floor
  (`SUGGEST_FREE_FLOOR`) instead of zero, so the best runner into it is still shown.
- **Several pockets.** The opened space can form separate pockets (connected areas above `POCKET_FRAC` of the peak,
  each holding at least `POCKET_MIN_SHARE` of the space, up to `MAX_POCKETS`). The main star goes to the best spot
  overall; each other pocket gets its own, smaller star for its best runner (a different player), and a row tagged
  *other pocket* in the table.
- **Never suggested:** the player on the ball (the attacker closest to it, within `CARRIER_R_M`), anyone in an offside
  position at that frame (in the opponent's half, ahead of the ball and of the second-last defender by more than
  `OFFSIDE_TOL_M`), a mover for space his own pull opened, center-backs and keepers.
- **Contested** asks whether a pass played into the spot now would work (`pass_risk`). Two checks: the **pass's
  path** (every defender's chance of reaching a point on it before the ball, combined, so more defenders in the way
  make it harder; contested above 50%) and the **spot** (a defender gets there more than `SPOT_MARGIN_S`, 1.5 s,
  before the receiver can take the ball). The ball leaves after `BALL_LAUNCH_S`, plus `PASSER_TURN_S_PER_90` per 90
  degrees the passer has to turn beyond 45 if he is running away from the pass, and travels at `BALL_SPEED`. The
  receiver loses `TURN_S_PER_90` per 90 degrees of turn. About 47% of suggestions on the pose matches are contested.
  The arrow's color shows how open the pass is (`openScore` in `space.js`: the lower of "not cut out on the way" and
  "not beaten to the spot", 0-100): the attacking team's color when open, gray when contested, almost flat below 25
  and above 75 with the change in between. Contested ones are also dotted with a hollow star, and the table tags the
  player *contested*. *Gets there first* is separate: the runner's chance of beating every defender to the spot.
- **Star placement.** On screen the star goes to the middle of the teammate's best area (cells scoring at least
  `TARGET_AREA_FRAC` of his best), not its edge, so it sits in the gap rather than at the nearest corner of it.
- **Click a star** for the numbers behind it: pass length and time, the runner's time and turn, the quickest
  defender, both margins and the verdict. The suggested player has a ring around him; arrows are thin.
- **Possession check.** When a defender is closest to the ball (within `CARRIER_R_M`), a note under the table says
  the possession tag may be off at that frame; SkillCorner's tag still decides which team is attacking.
- These options apply to the dashboard only (`SUGGEST` in `app/dashboard.py`); scoring uses `find_beneficiary`'s
  defaults, so saved results and the next-pass validation are unchanged until you adopt them in a rescore.
- **Click a player:** attackers show where they can get before the quickest defender; defenders show how far they are
  from where they would have been. Click again to clear.
- **Teammate names and shares** appear only when you hover over or click a player, to keep the pitch clean. Any
  teammate with at least 5% of the usable space shows his share and time to his best spot in the hover box.
- The table under the pitch shows who should go where at the current frame, with shirt numbers first.
- **Where.** Both lists have a *Where* column: the lane and depth of the center of the opened space at the end of
  the movement (a team play: its movers' centers, weighted by their space). L/R from the attack's point of view; mid,
  final, box. A play's summary gives the center at its peak. The *Space opened in* dropdown filters on the same label
  (wide, either wing, half-spaces, center, box, final third, middle third of the defense's half).
- **About this dashboard** (top of the page) defines every term: purpose, space created, pulled, movers, usable space,
  contested, zones, timeline and limitations.
- **Timeline.** Every play is shown for at least `MIN_VIEW_S` (5 s); short plays get context added equally before and
  after (`pad_window`), which is never scored.
- **Opening a play** starts at frame 0, the beginning of its window (before the movement); clicking the row that is
  already open does nothing, so use *Frame 0* to restart it. The list opens filtered to
  movements matched to a SkillCorner run; clear the Verify box to see everything.
- **Verify against known examples.** The dropdown under the filters lists only movements with an outside check:
  matched to a SkillCorner run, not a SkillCorner run (biggest space first), SkillCorner "dangerous", SkillCorner pushed/broke the line, next pass reached (or
  missed) the predicted runner, predicted runner was a SkillCorner passing option, in the blind review, or the blind
  review disagreed with the model. While verifying, the other filters are ignored. *This play* lists the checks, and two *Verify* layers draw
  SkillCorner's own run (dotted arrow) and its passing options (amber diamonds). The next-pass and review checks need
  the analysis notebook's Section 9 to have run (`validation_runs.pkl`); restart the dashboard afterwards.

---

### How the dashboard stays fast

Picking a play makes the server compute every frame once (usually 1–5 seconds; a spinner shows next to the title) and
send the whole play to the browser. Playing, pausing, scrubbing, switching layers and following a player then run in
the browser (`app/assets/space.js`), with no wait per frame. Clicking an attacker fetches his "where can I get to
first" map for the whole play in one short request. Type a clock like `P1 12:34` and press Go to explore any moment
without a movement selected.

---

## Settings and caching

The main settings are in Section 1 of `space_creation.ipynb`.

| Setting | Current | Meaning |
|---|---|---|
| `RUN_MIN_SPEED` | 2.24 m/s (5 mph) | speed to count as running (m/s; km/h ÷ 3.6) |
| `ABNORMAL_MIN_M` | 3.0 m | movement relative to the team's own shift needed to count as abnormal |
| `DEV_GROWTH_MIN` | 1.0 m | how much further from his expected spot a defender must get |
| `OCCUPIED_R` | 5.0 m | a pulled defender's spot is still held if a teammate is this close |
| `BEN_EXCLUDE_GROUPS` | GK, CB | never suggested as the player to run into the space |
| `TEAMPLAY_JOIN_S` | 1.0 s | a movement joins a team play if it starts within this of the play's end |
| `PIPELINE_VERSION` | v6 | results are cached per version |
| `BASELINE_VERSION` | shape-v1 | the expected-position model is cached per version |

The beneficiary weights (`W_SPACE`, `W_VALUE`, `W_FREE`, `W_REACH`, `OPEN_SCALE_M`) are in Section 13. They only
affect the visuals and need no rescore.

**What to rerun after a change**

| Changed | Do this |
|---|---|
| Visuals, beneficiary weights, taxonomy | Run the notebook (cached, minutes), `extract_core.py`, restart the dashboard |
| Run speed, drag rules, scoring code | `RERUN_PIPELINE = True` once (or a new `PIPELINE_VERSION`), then as above |
| Expected positions, roles, phases, match list | `REBUILD_BASELINE = True` and `RERUN_PIPELINE = True` once |
| New blind-review sample | A new `REVIEW_NAME` in the analysis notebook (keeps the old answers) |

Set the switches back to `False` afterwards. Restarting the kernel is safe: everything slow is cached on disk.
`MATCH_IDS = [1925299, 1996435]` runs only the pose games as a quick test; the baseline is then fitted on one other
game only, so use all 20 matches for real results.

---

## Improving the model with the validation loop

From here on, changes to run detection and space creation are judged against the validation scorecard
(`space_analysis.ipynb`, Sections 5 and 9) instead of by eye alone. One iteration:

1. **Change one thing** in `space_creation.ipynb` (a threshold in Section 1, a rule in Sections 7–8) and give it a new
   `PIPELINE_VERSION` (`"v7"`, `"v8"`, ...). The version keeps each attempt's results and scorecard separate, so
   nothing is overwritten and you can go back.
2. **Rescore:** run the definitions notebook (a new version rescores on its own), then **always**
   `python scripts\extract_core.py`. Everything else (dashboard, analysis notebooks, their caches) reads settings
   from `core.py`; skipping this step mixes new movements with old settings and old caches.
3. **Validate:** run the analysis notebook. A new version builds its own validation cache
   (`validation_pass_<version>.pkl`) and writes `validation_scorecard_<version>.csv`.
4. **Compare** the scorecards side by side:
   ```
   python -c "import pandas as pd; a=pd.read_csv('data/outputs/validation_scorecard_v6.csv'); b=pd.read_csv('data/outputs/validation_scorecard_v7.csv'); print(a.merge(b, on='check', suffixes=('_v6','_v7'))[['check','result_v6','result_v7']].to_string())"
   ```
5. **Look at examples** in the dashboard with the Verify filter (restart it first): rows where the next pass
   went to someone else (✗), and SkillCorner runs we missed or credited with no space.
6. **Log it** in the project doc's settings log (what changed, the scorecard change, kept or reverted).

What each check tells you when tuning:

| If this moves | It says |
|---|---|
| Runs found (recall / precision vs SkillCorner) | Run detection: missing runs, or flagging movements that aren't runs |
| Ball goes to the predicted runner; pass lands in the green | Whether the space and "who should go where" are real |
| Random moments credited with a drag (placebo) | Whether the drag rule is too loose |
| Rankings under other thresholds; split-half stability | Whether results depend on exact settings or luck |
| Defenders' distance from expected spot | The counterfactual baseline itself |

Keep the comparison fair: use the same matches for every version, and the full 20 for numbers you present. With
`MATCH_IDS` limited to the pose games, the baseline is fitted on one other game and recall only covers those two
matches.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `UnicodeDecodeError ... 'charmap'` | Run with Anaconda's Python, or `python -X utf8 ...` |
| `WinError 32 ... being used by another process` during `pip install` | Close everything running Python, then retry. Run the environment check above: the failed install may have half-replaced a package |
| `compiled using NumPy 1.x cannot be run in NumPy 2.x` / `numpy.core.multiarray failed to import` | Pip upgraded numpy in Anaconda. Close all Python programs, then `pip uninstall -y numpy` and `conda install --force-reinstall numpy matplotlib`. If conda fails: `pip install "numpy<2" --force-reinstall --no-deps` |
| `ModuleNotFoundError` (dash, plotly) | `pip install dash plotly` in the environment you run with (nothing else) |
| Dashboard list is empty | Pick a match that was scored; untick "Pulled a defender"; read the count line under the list |
| `WARNING: core.py says PIPELINE_VERSION = ...` | `core.py` is older than your results: `python scripts\extract_core.py`, then restart the notebook kernel or dashboard. Rerun anything that ran in the meantime (caches are named by version, so stale settings reuse the wrong cache) |
| Dashboard shows old behavior | `python scripts\extract_core.py`, restart, hard-refresh the browser (Ctrl+F5) |
| A notebook can't find the data | Run it from `notebooks/` (nbconvert does this automatically) |
| Tracking files ~130 bytes | Git LFS pointers: `git lfs pull` in `data/opendata` |

---

## Data and references

- SkillCorner open data, A-League 2024/25: tracking (broadcast, 10 fps), Dynamic Events, phases of play, body pose.
- Fernández & Bornn (2018), *Wide Open Spaces*: pitch control and space value.
- Mendes-Neves et al. (2025), *A Neighbor-based Approach to Pitch Ownership Models in Soccer*: uncertainty and model
  disagreement behind the defensive line.

Keep these out of git (`.gitignore`): `data/opendata/`, `data/cache/`, `data/outputs/`, `figures/review*/`.

## Who pulled whom (dashboard)

Scoring credits a pull to a movement when the defender tracked that player (nearest attacker for at least half the
movement, moving with him, out of position and getting further out). On screen, `attribute_pull` checks each pulled
defender again over the play, from the start of the movement to the frame shown:
- **Didn't track back.** If his spot moved away from him more than he moved away from it (his own movement is under
  `LEFT_SHARE` of the gap) *and* he barely moved himself (under `LEFT_MAX_MOVE_M`, 2 m beyond his team's shift),
  nobody pulled him: no line from a mover, and the hover says so. The space still shows. A defender who clearly moved
  (for example stepping toward the ball carrier) is never put in this group; he goes to the best explanation below.
- **Best explanation.** Otherwise each mover in the play, and the player on the ball, is scored by how well his
  movement lines up with the defender's (relative to each team's shift) and how close he stayed (`ATTR_DIST_M`;
  anyone further than `ATTR_MAX_M` on average is ruled out). The best one gets the line. When it is the player on the
  ball, the defender was drawn to the ball (pressing), shown as such.
- **Nobody nearby.** If no candidate within `ATTR_MAX_M` explains it, no line is drawn.

`PULL_RULES_IN_SCORING` (off) applies the didn't-track-back and pressing rules to scoring too; it needs a rescore and
a new `PIPELINE_VERSION`. Center-backs can pull defenders like anyone else; they are only never *suggested* as runners.

## Positions (dashboard)

Roles come from SkillCorner's match sheet (the player's listed position for the match). `roles_now` swaps left and
right when a player has spent the last `ROLE_LOOKBACK_S` (45 s) on the other side of the pitch, so a listed LW playing
on the right reads "RW (listed LW)". Display only for now; the expected-position model still uses the listed roles.

## How strict a movement has to be

`RUN_PRESET` in `space_creation.ipynb` switches what counts as a movement:
- `"broad"` (default, the v8 results): at least 5 mph (2.24 m/s) for 0.7 s, at least 3 m from the ball.
- `"strict"`: closer to SkillCorner's runs without matching them: at least about 7.8 mph (3.5 m/s) for 1.0 s,
  covering at least 5 m in a straight line.
The preset is added to `PIPELINE_VERSION` ("v8-strict"), so each keeps its own per-match results. To use strict,
set it, rerun `space_creation.ipynb` (a full rescore, several hours), then `extract_core.py` and the other notebooks.
To go back, set `"broad"` and rerun the same steps: the broad per-match results are still cached, so
`space_creation.ipynb` takes minutes, not hours. The dashboard and reports always show whichever preset ran last.

## Set pieces and settled possession

**Set pieces.** Movements during a set-piece restart are left out of the dashboard lists, team plays, blind reviews and
the zone and defending reports (`loader.play_flags`, column `set_piece`; `SET_PIECES` = corners, free kicks and goal
kicks; add `"throw_in"` to leave throw-ins out too). The window runs from just before the restart (SkillCorner's
`game_interruption_before`) until possession has moved on `SET_PIECE_PASSES` times (the restart pass and one more), or
to the end of a set-play phase that started with it, whichever is later, and never longer than `SET_PIECE_MAX_S`.
What follows still counts. The run comparison and validation notebooks still include them.

**Settled possession.** `poss_spell_s` is how long the team's spell on the ball around a movement lasted (consecutive
SkillCorner possessions by one team). The *Settled possession* filter (on by default) and new review sets keep spells
of at least `SETTLED_POSS_S` (3 s), so scrambles and one-touch turnovers drop out. Movements outside any spell are kept.

## Blind review (dashboard tab)

The **Blind review** tab replaces the GIF review: every case plays in the dashboard itself, so it always matches the
current drawing style.
- **Draw a new review set** samples from every loaded match (30 by default), grouped by match: about 80% individual
  movements (35% the ones with the most space, the rest random credited ones) and about 20% team plays. Every case has
  contours. Tick *Also draw movements the model didn't credit* to add random uncredited movements and a few with poor
  tracking (these have no contours on purpose; they measure misses). Set pieces are left out, and a new set skips
  cases from earlier sets. Draw as many sets as you like; older ones are kept.
- **Short windows.** When a credited movement's window is so short that its start, peak and pass overlap and no
  contour forms, the drawing starts up to `CONTOUR_LEAD_S` (2 s) before the movement's start, labeled as such. Only
  plays that otherwise show no contours get this.
- **Previous / Next** buttons sit above the pitch and again below the notes box.
- **Blind first.** A case opens with only the players, the ball and the movement's path: no contours, pulled
  defenders, suggestions, legend, peak or pass marks, or run-type label. Answer the blind questions, then **Reveal the
  model** and answer the rest. Blind answers lock once you reveal.
- **On reveal** the panel says what the model decided ("no pulled defender", "pulled but no usable space", or the
  space it credits), so an empty pitch isn't mistaken for a missing drawing.
- **Answers save as you click** (notes when you click away from the box). ✓ marks a case with every question answered,
  ½ one with the blind questions answered.
- **Edit the checklist** to add a question (blind or after the reveal) or delete one. The checklist is shared by every
  set (`questions.json`); deleting hides a question but keeps answers already given.
- **Results so far** tallies yes-rates with 95% intervals ("unsure" left out) and, for the blind questions with a
  model counterpart ("pulled a defender", "opened space"), how often your blind answer agrees with the model, how
  much of what you saw it catches and how often it credits something you didn't see. Space under 0.0005 counts as
  none. New sets leave out set pieces and unsettled possession. It writes `summary.md` and
  `results.csv` into the set's folder.

Files: `data/reviews/` (`data/quick/reviews/` in quick mode): `questions.json`, and per set `cases.csv` (with the
model's own answers), `answers.csv`, `summary.md`, `results.csv`. Code: `src/spacecreation/review.py`.

## Contour styles

*Usable space* is drawn as slightly translucent lines over a stronger shaded area, in the same color as the
suggestion arrow: the attacking team's color when the best pass into it is open, fading toward gray as it gets
contested (never below 35% team color, so it stays readable). *Space created* uses the same color, fainter. The main
star is slightly smaller than before; pocket stars smaller still.

**Contested.** A suggestion is contested when the chance a defender cuts the pass lane (all defenders combined, with
the passer's turn) is over `LANE_CONTEST_P` (0.45), or the receiver arrives more than `SPOT_MARGIN_S` (1.5 s, turn
included) after the nearest defender. About half of suggestions are contested.
*Who controls the pitch* is a soft spray in each team's color: five strokes from wide and very faint to narrow and
stronger, so it fades toward its edges, rather than a thin line.

## Timeline

Plays show at least `MIN_VIEW_S` (5 s) and at least `PASS_AFTER_S` (2 s) after the pass; the box beside the timeline
gives the match clock with frames (period, mm:ss:ff at 10 frames a second). The play's title is in the attacking
team's color. A dashed amber *window ends* tick marks where the movement's (or team play's) own window ends; frames
after it are padding for viewing only.

## Plays worth showing

- Brisbane FC team play at P2 61:45 (5 movements, space 0.044, right half-space · box): a clean example of pulled
  defenders opening space in the box. Flagged by Ben as a showcase candidate.

## Known limitations

- **Possession tags.** Which team is attacking comes from SkillCorner's possession tags. Now and then a play starts
  late or a team is tagged in possession when it isn't; the dashboard flags frames where a defender is closest to the
  ball, but the suggestions still follow the tag.
- **Offside** is judged from positions at the frame shown, not at the moment a pass would be played.
- **Team-play totals** add each mover's space, so two movers pulling the same defender count it twice.
- **Ball height** isn't in the tracking data: lofted passes are treated like passes along the ground.
- **Tracking glitches.** Very occasionally a player isn't tracked correctly (for example a "ghost" passer who plays
  the ball but isn't captured at that moment). These come from the data and can't be fixed here.
- **Positions** are the match-sheet roles, with only left and right adjusted on screen.
- **Where** uses the center of the opened space, which leans toward the middle of the pitch when space opens on both
  sides.
- **Broadcast camera cuts.** The tracking is from broadcast video. When the camera cuts to a close-up, off-screen
  players are extrapolated and can jump (review set 2, case R09: Ibusuki, Western United, P1 13:27). The model held up
  in that case, but positions in those frames are estimates.
- **Throw-ins** are kept on purpose (unlike corners, free kicks and goal kicks); short windows around them often give
  no contours.
- **Pass difficulty.** The open/contested call is a little generous: reviewers sometimes judged the suggested pass
  harder than shown (review set 2: R12, R21, R29).
- **Marginal pulls.** Small pulls where the expected position nearly overlaps the actual one are credited but hard to
  see (R23). `DRAG_MIN_DEV` is the setting to raise at the next rescore.
- **Second defenders.** The model sometimes misses a second pulled defender (about 1 in 4 reviewed cases, set 1 more
  than set 2). `DRAG_MIN_SHARE` is the setting to lower at the next rescore.

## Review findings

Pooled over both blind review sets (60 cases, pipeline v8; "unsure" left out, 95% intervals):

| question | answered | yes |
|---|---|---|
| Real movement | 51 | 96% (87–99%) |
| Pulled a defender | 46 | 93% (82–98%) |
| Opened usable space | 43 | 91% (78–96%) |
| Tracking looks wrong | 58 | 0% (0–6%) |
| Marked pulled defenders correct | 42 | 90% (78–96%) |
| Model missed a pulled defender | 39 | 23% (13–38%) |
| Contours are the space that opened | 42 | 88% (75–95%) |
| Suggested teammate sensible | 44 | 91% (79–96%) |
| Open / contested call right | 38 | 79% (64–89%) |

Blind answers agree with the model 78% (pulled) and 79% (space); the model credits something the reviewer didn't see
3% and 0% of the time. Set 2 alone: real 100%, marked defenders 95%, contested call 95%.

Themes from the notes:
- **"No contours"** (8 of set 2's cases) were all cases the model didn't credit (sampled to catch misses) or with poor
  tracking. Review sets now require contours unless you tick the uncredited option, and the reveal says what the
  model decided.
- **Possession tagging** windows that run too long or a misassigned possession (R03, R07, R24): see Known limitations.
- **Passes a bit harder than suggested** (R12, R21, R29): contested thresholds tightened (`LANE_CONTEST_P` 0.45, lane
  risk now combines all defenders and the passer's turn).
- **Marginal pulls / center-back drawn** (R18, R23) and **missed second defenders** (R25, R27): candidates for the
  tuning rescore (`DRAG_MIN_DEV`, `DRAG_MIN_SHARE`).
- **Showcase-quality cases:** R04, R16, R17, R19, R22, R30 (set 2).
