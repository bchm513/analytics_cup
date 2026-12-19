# Developer guide

The full working guide to the project: structure, setup, every notebook section, the dashboard, settings and caching,
the tuning loop, and troubleshooting. The submission write-up is the top-level `README.md`.

---

## What's in the project

```
analytics-cup-football/
├── notebooks/
│   ├── 01_pipeline.ipynb      definitions and scoring: everything the dashboard needs (run first)
│   ├── 02_validation.ipynb    every check behind "Does it hold up?", the scorecard, the Verify filter's data
│   ├── 03_skillcorner_runs.ipynb   SkillCorner's runs vs our space-creator movements
│   ├── 04_where_space_opens.ipynb  zones (5 lanes × 3 depths), defenses, team and player space maps (README figure)
│   └── extras/                earlier exploration, kept on record (not run by run_all.py)
│       ├── exploration.ipynb  two lenses, pose, run xThreat, leaderboards, case studies (from the old analysis notebook)
│       └── defending.ipynb    the full defender's-side notebook
├── src/spacecreation/
│   ├── core.py                analysis code, generated from 01_pipeline.ipynb (don't edit by hand)
│   ├── loader.py              loads the notebook's cached outputs into core
│   ├── review.py              the blind review tab: review sets, answers, tallies
│   ├── figures.py             the space maps: teams, defenses and players (the README figure)
│   ├── tendencies.py          showcase plays as player, team and league tendencies (notebook 04, section 9)
│   └── api.py                 small public API: load, movements, top_space_creators, score_movement
├── app/
│   ├── dashboard.py           the interactive dashboard (Dash + Plotly)
│   ├── showcase.csv           the showcase plays the quick view opens on
│   └── assets/                drawing and playback in the browser (space.js) and styling (style.css)
├── scripts/
│   ├── get_data.py            downloads the competition data (--quick: two matches; --pose: all plus pose)
│   ├── run_all.py             runs everything in order (--quick: opens the dashboard on quick_results/)
│   ├── extract_core.py        regenerates src/spacecreation/core.py from the notebook
│   ├── fit_pass_model.py      fits the pass-success model (data/outputs/pass_model.pkl) and its report
│   ├── fit_room_threshold.py  fits ROOM_MIN_M2, the free room a suggestion needs (data/outputs/room_threshold.json)
│   ├── score_usable.py        usable space per credited movement (data/outputs/usable_space.csv)
│   ├── add_gross_space.py     gross and lost space per credited movement (data/outputs/space_gross.csv)
│   ├── export_quick_bundle.py saves the full run's results for the two quick matches into quick_results/
│   ├── export_showcase.py     works out the showcase plays ahead (quick_results/showcase_plays.json.gz)
│   ├── showcase_context.py    each showcase play as a player, team and league tendency (zones/showcase_context.md)
│   ├── check_quick_bundle.py  checks the quick view gives the same results as the full run
│   └── dev/                   one-off checks used while tuning (see scripts/dev/README.md): counts, version
│                              comparisons, feature importance, rule checks, tidy_in_place.py
├── data/
│   ├── opendata/              SkillCorner open-data repo (cloned; not committed)
│   ├── cache/                 parsed tracking, expected-position baseline, pose (not committed)
│   └── outputs/               per-match results, runs_enriched.pkl, passes.csv, tables (not committed)
├── quick_results/             the full run's results for the two quick matches (committed; no tracking)
├── models/                    the fitted pass model and room threshold (committed)
├── figures/                   generated figures (case studies, review, validation, run comparison; not committed)
├── docs/
│   ├── DEVELOPER_GUIDE.md     this file
│   ├── METHODS.md             the model as equations
│   ├── RESULTS.md             the full results behind the README's summary
│   ├── FINAL_REVIEW.md        the final review by eye (310 cases)
│   └── img/                   the README figures (see img/README.md)
├── examples/quickstart.py     using the API: top creators, rescoring a movement
├── tests/                     unit tests (pytest) and a smoke test on saved results
├── pyproject.toml             installable package (pip install -e .)
├── README.md                  the submission write-up
├── requirements.txt
├── requirements-quick.txt   # the quick view's packages only
└── LICENSE.md
```

**Reorganized on 1 Dec 2026** (no logic changed; `core.py` came out identical apart from its header line):

| Old notebook | Now |
|---|---|
| `space_creation.ipynb` | `01_pipeline.ipynb` |
| `space_analysis.ipynb` | `02_validation.ipynb` (old sections 5 and 9, now 2 and 3); the other sections moved to `extras/exploration.ipynb`, except the GIF blind review (old 8), which the dashboard's Blind review tab replaced |
| `run_comparison.ipynb` | `03_skillcorner_runs.ipynb` |
| `space_zones.ipynb` | `04_where_space_opens.ipynb` (with the defending team table added as section 4) |
| `defending.ipynb` | `extras/defending.ipynb` |

Output folders kept their names (`data/outputs/run_comparison/`, `figures/zones/` and so on), so nothing already
saved needs moving.

---

## Setup (once)

### 1. Data

From the project folder (needs git with [Git LFS](https://git-lfs.com)):

```
python scripts/get_data.py --pose     # every match plus the body-pose files (~3 GB): for a full run
python scripts/get_data.py --quick    # only the two quick matches' tracking (~190 MB): enough for the quick view
```

This clones SkillCorner's open data into `data/opendata`, pulls the tracking files with Git LFS, and (with `--pose`)
downloads the two body-pose matches from Hugging Face. Each `matches/<id>/<id>_tracking_extrapolated.jsonl` should be
around 100 MB; a file of about 130 bytes is only an LFS pointer, and the script tells you if any are left. Without the
pose files `extras/exploration.ipynb` falls back to the 12-second sample.

### 2. Environment

Python 3.11 or newer, in a fresh virtual environment:

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The versions are pinned to the ones the results were made with (numpy 2.3.3, pandas 3.0.1, scipy 1.16.2,
scikit-learn 1.7.2): the saved models and quick results (`models/`, `quick_results/`) only load reliably, and only give
the same numbers, with those. In Anaconda, make a new environment (`conda create -n cup python=3.12`, then the `pip`
line) rather than installing into `base`: pip replacing Anaconda's own numpy or scipy breaks the packages built against
them.

`requirements-quick.txt` holds only what the quick view needs (the same pinned numpy, pandas, scipy and scikit-learn,
plus matplotlib, dash and plotly). It installs about half as many files as `requirements.txt`, which matters most on
Windows, where the install is most of the quick view's time. The notebooks, tests, pose and data tools need the full
`requirements.txt`; `run_all.py --quick` never imports them.

**Before any `pip install` on Windows:** close everything that runs Python (the dashboard, VS Code, Jupyter). Windows
locks files that are in use, and an install that fails halfway (`WinError 32 ... being used by another process`) can
leave packages half-replaced.

**Check the environment** (should print `ok` and the numpy version):

```
python -c "import numpy, scipy, sklearn, matplotlib, dash; print('ok', numpy.__version__)"
```

---

## Running it

**Everything in one command** (from the project folder):

```
python scripts\run_all.py --quick     # the quick view: opens the dashboard on quick_results/ (nothing to compute)
python scripts\run_all.py             # all matches: 01 → 02 → 03 → 04 (several hours on a rescore)
python scripts\run_all.py --skip-analysis   # all matches, scoring only, then the dashboard
```

Quick mode (`SPACECREATION_QUICK=1`, set by `--quick`) reads the full run's saved results for the two pose matches
from `quick_results/` (see *The quick view* below). `--quick --rescore` scores the two matches locally instead, with
its own cache, results and figures under `data/quick` and `figures/quick`, so it never touches a full run. Executed
copies of the notebooks go to `data\executed` (or `data\quick\executed`); the notebooks in the repo stay clean.

**Or step by step:**

From the Anaconda Prompt, in the project folder (keep the quotes; the path has spaces):

```
cd "C:\path\to\analytics-cup-football"
```

**1. Pipeline** (all the scoring; over an hour on a full rescore (v_final, Dec 2026), a few minutes when cached)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\01_pipeline.ipynb
```

**2. Sync the dashboard's code with the notebook**

```
python scripts\extract_core.py
```

**3. Validation** (reads saved results; the per-match validation pass is cached by pipeline version)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\02_validation.ipynb
```

**3b. SkillCorner runs** (scores every SkillCorner run with the same space model, cached match by match)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\03_skillcorner_runs.ipynb
```

**3c. Where space opens** (seconds; reads saved results; writes the README's space map)

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\04_where_space_opens.ipynb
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

**`01_pipeline.ipynb` (definitions and scoring)**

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

**`02_validation.ipynb` (does it hold up?)**

| Section | What it does |
|---|---|
| 1 | Setup |
| 2 | Checks: 2.1 run detection vs SkillCorner; 2.2 the per-match validation pass (cached); 2.3 next-pass test; 2.4 SkillCorner passing options; 2.5 pass outcomes; 2.6 defensive-line flags; 2.7 possession outcomes; 2.8 expected-spot accuracy vs baselines; 2.9 placebo moments; 2.10 split-half stability; 2.11 threshold sensitivity; 2.12 other checks against SkillCorner |
| 3 | Validation scorecard (`data/outputs/validation_scorecard.csv` and `validation_scorecard_<version>.csv`, `figures/validation/scorecard.png`) and the per-movement checks the dashboard reads (`data/outputs/validation_runs.pkl`), including verdicts from every set in the Blind review tab. The scorecard's blind-review row uses only the final review set: set `FINAL_REVIEW` to its name; until then it reads "pending final review" |

The heavy pass (one scene per movement at its next pass, plus placebo and sensitivity reruns) is cached in
`data/outputs/validation_pass_<PIPELINE_VERSION>.pkl`; set `VAL_REBUILD = True` in 2.2 to redo it.

**`03_skillcorner_runs.ipynb` (SkillCorner runs vs space-creator movements)**

| Section | What it does |
|---|---|
| 2 | Coverage: which SkillCorner runs our detector catches (by type, phase, speed, length) and why it misses the rest (the detector's rules replayed over SkillCorner's window) |
| 3 | Three groups (SkillCorner only, both, ours only) measured with the same tracking features; effect sizes |
| 4 | Space created by each group, with every SkillCorner run scored on its own window by the same model |
| 5 | Two depth-3 decision trees: what makes a movement create space, and what separates our space creators from SkillCorner's runs |
| 3.1–3.2 | Plain-language movement types for every group, and whether untagged movements are pieces of SkillCorner runs |
| 4 | Space created against a noise floor: random windows (and players standing still) scored by the same model |
| 6–7 | Top untagged examples to check in the dashboard, and the full write-up in `data/outputs/run_comparison/report.md` (tables as CSVs, figures in `figures/run_comparison/`) |

**`04_where_space_opens.ipynb` (where space opens)**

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
| 4 | Defenses: defenders pulled per 30 min of opponent possession, share of pulls covered by a teammate, space conceded (from the old defending notebook; `data/outputs/zones/defenses_pulled_covered.csv`) |
| 5 | Players: top 10 for wide, half-spaces, center, penalty box, final third or box (per 30 min; at least 90 min with the ball, 20 in quick mode) |
| 6 | Which movement types open space in which lane, and how much of it reaches the box |
| 7 | Space maps by team (`docs/img/space_map.png`, kept for reference) and the defenses' version, see *Space maps* below |
| 7b | Player maps: the README figure (`docs/img/space_map_players.png`), `figures.player_maps` |
| 8 | `data/outputs/zones/summary.md`, CSVs, heatmaps in `figures/zones/` |

**`extras/` (on record, not run by `run_all.py`)**

- `exploration.ipynb`: sections moved out of the old `space_analysis.ipynb` on 1 Dec 2026, unchanged apart from their
  headings (each notes its old section): two lenses (old 2), pose (old 3), run xThreat (old 4), leaderboards (old 6),
  case studies and the showcase finder (old 7), next steps (old 10). The old GIF blind review (old 8) was dropped.
- `defending.ipynb`: the old defending notebook, whole (its section 2 also lives in `04`, section 4).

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
  `02_validation.ipynb` Section 3 to have run (`validation_runs.pkl`); restart the dashboard afterwards.

---

### The quick view (what a grader runs)

A grader clones the repository and runs, from its folder:

```
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-quick.txt   # the quick view's packages only
python scripts/get_data.py --quick      # the two quick matches' tracking, ~190 MB
python scripts/run_all.py --quick       # opens the dashboard
```

Timed on Windows from a fresh clone with no pip cache (2026-12-15): clone 0:07, environment 0:14, install 3:30,
download 0:45, then 1–2 minutes until the first play can be watched: about 6 minutes in all.

Measured on the author's laptop (2026-12-14): the download is under a minute (clone 181 MB at 16 MB/s plus 186 MB of
tracking), the dashboard is up a few seconds after `run_all`, and nothing is scored. What makes that work:

- **`quick_results/`** (in the repository, ~43 MB): the full run's results for matches 1925299 and 1996435, written by
  `scripts/export_quick_bundle.py` at the end of every full `run_all.py`. Movements (`runs.pkl`), passes, usable space,
  the validation checks, the value surface from all 20 matches and the expected-position model cut down to the league
  sums plus the two matches' own part (so each is still scored by the model of the other 19), and `manifest.json`
  (versions, sizes). No tracking. Text columns are saved as plain objects, because pandas 3 otherwise stores them with
  pyarrow, which a grader's install doesn't have; the export refuses to finish if a table still needs pyarrow.
- **`models/`**: the pass model and the room threshold, fitted on all 20 matches (copied by the export too).
- **`scripts/check_quick_bundle.py`**: loads the full way and the quick way and compares every input and the space a
  few movements create; all "same" on 2026-12-14.
- **The dashboard in quick mode**: only the *Individual movements* tab; a note under the title saying what the quick
  view is (and which pass model is in use); About items and Verify options it can't use are hidden; it opens on the
  showcase list (`app/showcase.csv`) when there is one, otherwise on credited pulls with no Verify filter.
- **Showcase plays saved ahead**: `scripts/export_showcase.py` (run at the end of `export_quick_bundle.py`) computes
  each showcase play exactly as a click would and saves them in `quick_results/showcase_plays.json.gz` (about 0.1 MB
  a play). The dashboard loads them at start ("Showcase plays saved ahead: n of N"), so they open in under a second
  with nothing computed on the grader's machine. **Rerun `python scripts/export_showcase.py` after editing
  `app/showcase.csv`**; plays missing from the file are computed in the background instead. A file from another
  pipeline version is ignored.
- **Preloading**: as soon as the server is up, a background thread loads the opening match's tracking, computes any
  showcase play not saved ahead, then loads the other match's tracking (`READY`; `PRELOAD = 15`). Any other play then
  opens in the few seconds its frames take to compute; one clicked before its match is loaded waits for that too.
  Tracking builds are serialized by a lock so a click and the preloader never build the same match twice.

**Updating it after a change to the model:** run the full project (`python scripts/run_all.py`, which ends with the
export), or after a partial rerun `python scripts/export_quick_bundle.py`, then `python scripts/check_quick_bundle.py`,
and commit `quick_results/` and `models/`. Test like a grader in a fresh copy:

```
robocopy . ..\cup-test /E /XD data figures .venv __pycache__ .git
cd ..\cup-test
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-quick.txt
python scripts/get_data.py --quick
python scripts/run_all.py --quick
```

Run the export in your own environment (the one that made the results), not in a test environment: a `(.venv)` left
active from `cup-test` can't read the full run's files.

**Showcase list** (`app/showcase.csv`): `match_id, player, clock, frame_start, note`; player and clock as the list shows
them (clock = the movement's start, matched within 3 s; `frame_start` optional and exact). Rows that match no movement
are printed at start-up. Only the two quick matches can be shown in quick mode.

### How the dashboard stays fast

Picking a play makes the server compute every frame once (usually 1–5 seconds; a spinner shows next to the title) and
send the whole play to the browser. Playing, pausing, scrubbing, switching layers and following a player then run in
the browser (`app/assets/space.js`), with no wait per frame. Clicking an attacker fetches his "where can I get to
first" map for the whole play in one short request. Type a clock like `12:34` and press Go to explore any moment
without a movement selected.

---

## Settings and caching

The main settings are in Section 1 of `01_pipeline.ipynb`.

| Setting | Current | Meaning |
|---|---|---|
| `RUN_MIN_SPEED` | 2.24 m/s (5 mph) | speed to count as running (m/s; km/h ÷ 3.6) |
| `ABNORMAL_MIN_M` | 3.0 m | movement relative to the team's own shift needed to count as abnormal |
| `ABNORMAL_AHEAD_M` | 2.0 m | ...and how far he must get ahead of that shift in his own direction of travel (v9: running with the play doesn't count) |
| `DRAG_MIN_SHARE` | 0.4 | share of the movement a defender must have the mover as his nearest attacker (0.5 until v8) |
| `DRAG_MAX_DIST_M` | 20 m | an off-ball mover can only pull a defender who stays this close on average (v9) |
| `PULL_RULES_IN_SCORING` | on (v9) | pressing and didn't-track-back defenders aren't credited to the mover |
| `DEV_GROWTH_MIN` | 1.0 m | how much further from his expected spot a defender must get |
| `OCCUPIED_R` | 5.0 m | a pulled defender's spot is still held if a teammate is this close |
| `BEN_EXCLUDE_GROUPS` | GK | never suggested as the player to run into the space |
| `CB_FINAL_THIRD_ONLY` | on | center-backs can be suggested, except into the final third (review set 4; until then never) |
| `PASS_LONG_M`, `PASS_LONG_SPAN_M`, `LONG_PASS_RISK` | 25 m, 30 m, 0.4 | passes past 25 m get harder, up to a 40% extra chance of going astray at 55 m: such spots count for less and read as more contested |
| `TEAMPLAY_JOIN_S` | 1.0 s | a movement joins a team play if it starts within this of the play's end |
| `PIPELINE_VERSION` | v9 | results are cached per version |
| `BASELINE_VERSION` | shape-v1 | the expected-position model is cached per version |

The beneficiary weights (`W_SPACE`, `W_VALUE`, `W_FREE`, `W_REACH`, `OPEN_SCALE_M`) are in Section 13. They only
affect the visuals and need no rescore.

**What to rerun after a change**

| Changed | Do this |
|---|---|
| Visuals, beneficiary weights, taxonomy | Run the notebook (cached, minutes), `extract_core.py`, restart the dashboard |
| Run speed, drag rules, scoring code | `RERUN_PIPELINE = True` once (or a new `PIPELINE_VERSION`), then as above |
| Expected positions, roles, phases, match list | `REBUILD_BASELINE = True` and `RERUN_PIPELINE = True` once |
| New blind-review sample | *Draw a new review set* in the dashboard's Blind review tab (keeps the old sets) |

Set the switches back to `False` afterwards. Restarting the kernel is safe: everything slow is cached on disk.
`MATCH_IDS = [1925299, 1996435]` runs only the pose games as a quick test; the baseline is then fitted on one other
game only, so use all 20 matches for real results.

---

## Improving the model with the validation loop

From here on, changes to run detection and space creation are judged against the validation scorecard
(`02_validation.ipynb`, Sections 2 and 3) instead of by eye alone. One iteration:

1. **Change one thing** in `01_pipeline.ipynb` (a threshold in Section 1, a rule in Sections 7–8) and give it a new
   `PIPELINE_VERSION` (`"v7"`, `"v8"`, ...). The version keeps each attempt's results and scorecard separate, so
   nothing is overwritten and you can go back.
2. **Rescore:** run `01_pipeline.ipynb` (a new version rescores on its own), then **always**
   `python scripts\extract_core.py`. Everything else (dashboard, the other notebooks, their caches) reads settings
   from `core.py`; skipping this step mixes new movements with old settings and old caches.
3. **Validate:** run `02_validation.ipynb`. A new version builds its own validation cache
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
| `ModuleNotFoundError` (dash, plotly, ...) | `pip install -r requirements.txt` in the environment you run with |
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

`PULL_RULES_IN_SCORING` (on from v9) applies the didn't-track-back and pressing rules to scoring too: a defender who
pressed the player on the ball, or simply didn't track back, isn't credited to the mover. The code (`attribute_pull`,
`ball_carrier`) sits with the scoring rule in `01_pipeline.ipynb` section 8 so a rescore can use it. Center-backs can pull defenders like anyone else; they are suggested as runners anywhere but the final third.

## Positions (dashboard)

Roles come from SkillCorner's match sheet (the player's listed position for the match). `roles_now` swaps left and
right when a player has spent the last `ROLE_LOOKBACK_S` (45 s) on the other side of the pitch, so a listed LW playing
on the right reads "RW (listed LW)". Display only for now; the expected-position model still uses the listed roles.

## How strict a movement has to be

`RUN_PRESET` in `01_pipeline.ipynb` switches what counts as a movement:
- `"broad"` (default, the v8 results): at least 5 mph (2.24 m/s) for 0.7 s, at least 3 m from the ball.
- `"strict"`: closer to SkillCorner's runs without matching them: at least about 7.8 mph (3.5 m/s) for 1.0 s,
  covering at least 5 m in a straight line.
The preset is added to `PIPELINE_VERSION` ("v8-strict"), so each keeps its own per-match results. To use strict,
set it, rerun `01_pipeline.ipynb` (a full rescore, several hours), then `extract_core.py` and the other notebooks.
To go back, set `"broad"` and rerun the same steps: the broad per-match results are still cached, so
`01_pipeline.ipynb` takes minutes, not hours. The dashboard and reports always show whichever preset ran last.

## Set pieces and settled possession

**Set pieces.** Movements during a set-piece restart are left out of the dashboard lists, team plays, blind reviews and
the zone and defending reports (`loader.play_flags`, column `set_piece`; `SET_PIECES` = corners, free kicks and goal
kicks; add `"throw_in"` to leave throw-ins out too). A restart is the first possession after the ball went dead,
tagged by SkillCorner on that possession (`game_interruption_before`) or on the one before it
(`game_interruption_after`; some restarts carry only one of the two). The window runs from when the ball went dead
(the end of the previous possession, at most `SET_PIECE_DEAD_MAX_S` = 60 s before), so players walking into position
for a goal kick don't count, until possession has moved on `SET_PIECE_PASSES` (3) times, or to the end of a set-play
phase that started with it, whichever is later, and never longer than `SET_PIECE_MAX_S` (20 s) after the restart.
(v10 changes, from review set 4's goal kicks R09 and R13: the dead-ball lead-in, the `_after` tag, one more pass; on
the test matches about 16% of movements now fall in a restart.)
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
- **Good-play buttons** fill a good play's answers in one click: Yes · Yes · Yes · No before the reveal, Yes · No ·
  Yes · Yes · Yes after it. Change any single answer afterward as usual.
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

**Pass success and contested (v10, from review set 5).** How easy a pass is was the most consistent note across the
reviews. The hand-made rule behind it (lane risk × spot risk) ranked real passes reasonably (AUC 0.83 on all 20
matches; it looked far worse on the two test matches, whose tracking is only a sample) but its percentages were off
(Brier 0.135). It is replaced by a **pass-success model**
(`scripts/fit_pass_model.py`):

- *Training data:* SkillCorner's Dynamic Events list every passing option a player on the ball had, each with
  SkillCorner's `xpass_completion`. That includes the passes not played, which is what a suggestion needs.
- *Features:* the same ones `core.pass_risk` measures for any spot (`PASS_FEATURES`): pass length; how far ahead of
  the nearest defender the ball stays along its path; the receiver's margin at the spot; defenders in, near and close
  to the line of the pass; defenders near the spot and the ball; the passer's and receiver's turns; how far forward
  and across the pass goes; the receiver's speed.
- *Model:* gradient-boosted trees, monotone where football says so (longer passes and nearer defenders never make
  it easier). Trained on SkillCorner's estimates rather than raw outcomes because it ranked real passes better on
  held-out matches (test matches: AUC 0.71 vs 0.62).
- *Calibration:* SkillCorner's estimates run a little high on hard passes (predicted 59%, completed 48%), so the
  trees' output is mapped onto real outcomes with isotonic regression, cross-fitted by match.
- *Result on all 20 matches* (48,274 options, 16,054 real passes, each predicted by a model that never saw its match):
  AUC 0.867 and Brier 0.100 before calibration, against SkillCorner's own xpass at 0.896 / 0.084 and the old rule at
  0.827 / 0.135. At the 70% threshold, 19% of real passes fall below it and half of those were completed.
- *Checks:* `data/outputs/pass_model_report.md` (AUC and calibration on real passes from matches the model never
  saw, next to SkillCorner's own xpass and the old rule) and `figures/pass_model/calibration.png`.
- *Use:* `loader.init` loads `data/outputs/pass_model.pkl`; without it the old rule is the stand-in.
  - A suggestion is contested below `PASS_OPEN_P` (70%).
  - Color fades from the team's color at 90% to gray at 45% or less; space contours fade to 30% strength at a 50%
    chance or less.
  - The spot: among the `PASS_CANDIDATES` best cells in a teammate's area, the one with the most space × chance of
    success (`W_PASS`), for the `PASS_AWARE_TOP` teammates with the most to gain; teammates are ranked the same way.
    This follows review case R17: the passer's view, not only the runner's.
- On the test matches, 71% of suggestions came out contested at 75%, so the threshold is 70%.

**Lead passes.** When the top runner has a free run toward goal from his spot of at least `LEAD_MIN_CLEAR_M` (10 m),
getting to every point on it `LEAD_MARGIN_S` (1 s) before any defender, and the pass there still has at least a
`LEAD_MIN_P` chance, the star moves up to `LEAD_MAX_M` (15 m) ahead toward goal (one step short of where the free run
ends) and its details say "Lead pass". The spot may go beyond the opened space; the run starts in it. About 1 in 35
suggestions on the test matches (R16, R20 yes; R21 too little room).
*Who controls the pitch* is a soft spray in each team's color: five strokes from wide and very faint to narrow and
stronger, so it fades toward its edges, rather than a thin line.

## No-contours note

When a play has no contours, a note above the pitch says why: the model credits no pulled defender, or it credits
pulled defenders but no space a teammate could use, or space opened that nobody could reach in time (faint lines
only). It also says when contours start early because the window is short, and when the mover is on camera in under
half the frames. In blind review the note stays hidden until you reveal the model. Code: `contour_notice` in
`app/dashboard.py`.

## Space maps (README figure)

`src/spacecreation/figures.py` draws where space opens on the pitch: a large league map (space per 30 minutes with
the ball, from each movement's value-weighted map of opened space in the opponent's half) and one small map per team
showing where its space opens compared with the league (orange more, purple less), with its volume against the league
average. `04_where_space_opens.ipynb` section 7 draws it for attacking teams and for defenses (`figures/zones/space_map_*.png`)
and, with all matches loaded, copies the team version to `docs/img/space_map.png` (no longer in the README). Set pieces are left
out; every team is shown, with its number of matches (most play about three of the 20).

## Timeline

Plays show at least `MIN_VIEW_S` (5 s) and at least `PASS_AFTER_S` (2 s) after the pass; the box beside the timeline
gives the match clock with frames (period, mm:ss:ff at 10 frames a second). The play's title is in the attacking
team's color.

**Viewing window** (v10, from review sets 4 and 5: plays used to run on well past the action). A movement is shown
from `GIF_PRE_S` (1 s) before it starts to `GIF_POST_S` (0.5 s) after it, or its peak, ends; a team play from
`TEAMPLAY_LEAD_S` before to `TEAMPLAY_BUFFER_S` after. The team's next pass is added, with `PASS_AFTER_S` (2 s)
after it, only when it comes within `PASS_SHOW_S` (2 s) of the end; a later pass is a new situation. Anything
shorter than `MIN_VIEW_S` (5 s) gets context, `PAD_BEFORE_SHARE` (two thirds) of it before the movement. Viewing
only: no rescore. (The *window ends* tick was removed.)

## Plays worth showing

- Brisbane FC team play at P2 61:45 (5 movements, space 0.044, right half-space · box): a clean example of pulled
  defenders opening space in the box. Flagged as a showcase candidate.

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
- **Pass difficulty.** The open/contested call was a little generous: reviewers judged the suggested pass harder than
  shown in 7 cases over sets 2 and 3 (R12, R21, R29; R24, R26, R28, R30). `LANE_CONTEST_P` lowered to 0.35 for v9.
  Passes are modeled along the ground at one speed, so a long or lofted pass is still only approximated.
- **Running with the play.** In transitions a mover can stand out from his team's average shift just by running with
  the attack (sets 2 and 3: R20; R11, R13, R15, R16). v9 adds `ABNORMAL_AHEAD_M`. Reviewers were themselves unsure on
  these (R11: "dragging defenders out of position, good job to capture"), so the rule is deliberately mild.
- **Attribution.** A defender is sometimes out of position for a reason other than the credited mover (set 3: R01,
  R07, R17, R19). v9 adds `DRAG_MAX_DIST_M` and turns on `PULL_RULES_IN_SCORING`.
- **Set-piece tagging.** A corner SkillCorner didn't tag as one can slip past the set-piece filter (set 3: R02).
- **Suggestions.** Occasionally a better runner is one coming back toward the opened spot (set 3: R18), or better
  space is out wide or behind the play (R22, R27); the suggestion picks the best single spot inside the opened space.
- **Marginal pulls.** Small pulls where the expected position nearly overlaps the actual one are credited but hard to
  see (R23). `DRAG_MIN_DEV` is the setting to raise at the next rescore.
- **Second defenders.** The model sometimes misses a second pulled defender (set 1: 35% of answered cases, set 2:
  11%, set 3: 7%). `DRAG_MIN_SHARE` lowered from 0.5 to 0.4 for v9.

## Review findings

**One case per moment.** A review set never holds two cases from the same moment: same match, windows within
`OVERLAP_GAP_S` (2 s) of each other, whether two players pulling defenders in one attack or a movement and its team
play (review set 4: R08/R10/R11, R26/R27). With *fresh only*, moments used in earlier sets are skipped too.

**Sizing the final review.** On v9 the pool is 3,950 reviewable movements and 3,772 reviewable team plays (7,722):
5% is 386 cases (±3 points on a yes-rate near 90%), 10% is 772 (±2). `python scripts/dev/count_examples.py` counts every scored movement and team play and the
review pool (the same rules as *Draw a new review set*), then gives the number of cases for 5% and 10% of it and how
precise each would be (`--pct 5 10 15` for other shares, `--by-match` for one row per match).

**Development reviews, not the reported accuracy.** These sets are feedback for tuning the model. The accuracy in the
README comes only from one large final blind review of the frozen model (planned at about 5–10% of all plays, drawn
at random), so the README's "By eye" line holds placeholders until then.

Pooled over the three development review sets (90 cases, pipeline v8; "unsure" left out, 95% intervals):

| question | answered | yes |
|---|---|---|
| Real movement | 73 | 96% (89–99%) |
| Pulled a defender | 66 | 95% (87–98%) |
| Opened usable space | 64 | 91% (81–96%) |
| Tracking looks wrong | 86 | 0% (0–4%) |
| Marked pulled defenders correct | 63 | 92% (83–97%) |
| Model missed a pulled defender | 67 | 16% (9–27%) |
| Contours are the space that opened | 67 | 91% (82–96%) |
| Suggested teammate sensible | 73 | 93% (85–97%) |
| Open / contested call right | 64 | 86% (75–92%) |

Set 4 alone (30 cases on v9, 6 team plays): real 100%, pulled 100%, marked defenders 100%, missed a defender 3%,
contours 100%, suggestion 92%, contested call 100%; "unsure" on real movement fell to 4 of 30 (two goal kicks, a
tracking burst, a very small pull), from 8 in set 3. Pooled sets 1–4 (120 cases): real 97%, marked defenders 95%,
missed a defender 12%, contours 94%, suggestion 93%, contested call 90%.

Set 3 alone (30 cases, a fifth of them team plays): real 95%, marked defenders 95%, contours 96%, suggestion 97%,
contested call 96%, missed a defender 7%. But "unsure" grew: 8 of 30 on *real movement*, mostly "running with the
play", which the yes-rates hide.

Themes from the notes:
- **"No contours"** (8 of set 2's cases) were all cases the model didn't credit (sampled to catch misses) or with poor
  tracking. Review sets now require contours unless you tick the uncredited option, and the reveal says what the
  model decided.
- **Possession tagging** windows that run too long or a misassigned possession (R03, R07, R24): see Known limitations.
- **Passes a bit harder than suggested** (R12, R21, R29): contested thresholds tightened (`LANE_CONTEST_P` 0.45, lane
  risk now combines all defenders and the passer's turn).
- **Marginal pulls / center-back drawn** (R18, R23) and **missed second defenders** (R25, R27): candidates for the
  tuning rescore (`DRAG_MIN_DEV`, `DRAG_MIN_SHARE`).
- **Showcase-quality cases:** R04, R16, R17, R19, R22, R30 (set 2); R05, R10, R12, R14, R20, R23, R25, R29 (set 3).

**Set 3 (v8 → v9).** Themes and what changed (details under Known limitations):

| Theme | Cases | v9 change |
|---|---|---|
| Running with the play | R11, R13, R15, R16 (and R20 in set 2) | `ABNORMAL_AHEAD_M` 2 m |
| Pull credited to the wrong mover | R01, R07, R17, R19, R08 | `DRAG_MAX_DIST_M` 20 m; `PULL_RULES_IN_SCORING` on |
| Missed second defender | R06, R09, R21, R27 | `DRAG_MIN_SHARE` 0.5 → 0.4 |
| Pass harder than suggested | R24, R26, R28, R30 | `LANE_CONTEST_P` 0.45 → 0.35 (display only) |
| Corner not tagged | R02 | none (data) |
| Better runner or space elsewhere | R18, R22, R27 | none (one-offs) |

On 600 sampled movements from the two test matches, v9 credits a pull 7.0% of the time (v8: 7.3%): 4 credits
dropped, 2 added. The distance cap alone at 15 m would have cut a quarter of all credits, so it was set at 20 m.
Check the effect with a fresh development review after the rescore.

**Set 9 (v11).** 30 cases: real 100%, pulled 100%, space opened 100% (11 unsure), marked defenders 100%, missed
0%, contours 100%, suggestion 100%, contested 100% (7 unsure). The space is right; the open questions are about pass
difficulty: R12, R13, R30 (a defender between passer and receiver), R28 (should read as little room). Data: R10 (a
keeper's long kick, like a goal kick), R18 and R24 (possession tagging).
- `scripts/dev/check_pass_lane.py`: real passes grouped by the nearest defender standing between passer and receiver
  (projection in the middle 70% of the pass), with completion and the model's chance; and SkillCorner's options by the
  same distance, with how often each was the one played. The model already sees blockers (`lane_margin`,
  `lane_defenders`, `line_dist`, `def_near_line`); this checks whether it sees enough of them. On the two test
  matches completion barely falls with a blocker within 1 m (likely lofted passes), and the model sits close to it.
- `scripts/dev/count_keeper_kicks.py`: long keeper kicks from open play (keeper possession ending in a long pass, not a
  restart), the set-piece window applied to them, and the movements, credited movements and review-pool cases inside.
  Two test matches: about 9 a match, 4.0% of movements, 1 of 26 pool cases. Full data (v11): 122 kicks (6.1 a match),
  1,928 movements (3.3%), 103 credited (2.7%), 85 of 3,317 pool cases (2.6%). Since then they are left out like set
  pieces (`loader.KEEPER_KICKS_AS_SET_PIECE`, `KEEPER_LONG_M` 35 m; `keeper_kick_windows`), applied when results load
  (no rescore); the script turns the switch off for its own count.
- Lane check, full data: the model follows completion in every band of the nearest defender between passer and
  receiver (within 1 m: completed 51.9%, model 55.5%; 1–2 m: 66.2% vs 66.1%; 8 m+: 95.0% vs 94.6%), and such options
  are played less often (24.6% within 1 m against 43.1% when clear). The model sees blockers; no rule added. It is
  about 3.6 points optimistic when a defender is within 1 m of the line, and those passes already average below the
  70.0% open cutoff.
- The space number now carries its unit: xT·m² (square meters of space, each counted by its xThreat), on the reveal
  text, the list column and the play summary (which also gives the usable space when score_usable has run).

**Set 10 (v11) and one runner, one defender per case.** 30 cases: real 100%, pulled 100%, opened space 100%, marked
defenders 100%, missed 0%, contours 96.3% (R01: "a really tight squeeze"), suggestion 100%, contested 100%. Notes: R21
(the ball is kicked away at once), R23 (a long keeper pass: drawn before the keeper-kick rule was loaded), R24 (very
short window).

From set 11 the blind review grades one runner and one pulled defender at a time (a finer grain grades the model
better). `review.new_set(per_defender=True)` gives each credited movement one of its pulled defenders, picked at random
(keepers only if there is no one else), saved as `defender_id`/`defender` in `cases.csv`; team plays are no longer drawn
(the dashboard passes `team_plays=None`). Opening such a case shows that movement with only that defender
(`analyse_play(idx, defender)` → `dragged_ids=[defender]`): his circle, his line and the space his pull alone opened;
the suggestion is the best runner into that space, and several runners can still be listed. The reveal text names him
and says how many others the movement pulled. Two after-reveal questions are reworded (same ids, so earlier answers
carry over): "Was the marked defender really pulled by this movement?" and "Is the marked space (the contours) the
space his pull actually opened?". Blind questions are unchanged; the title only names the defender after the reveal.

**Documentation review (2026-12-15).** Every notebook's markdown, the dashboard's About items and the guide checked
against the code. Fixed: 01's run thresholds (2.24 m/s, not 4 m/s), its pull test (now listed in full: share, cosine,
20 m distance, carries' 12 m draw, getting ahead of the team, expected spot from the start), gross and lost space, the
center-back rule and two dead section references; 02's scorecard row for the review (current checklist ids, "graded
with the model on screen", pointer to `docs/FINAL_REVIEW.md`) and the review columns it exports; the dashboard's
review checks (current ids), *Limitations* (attribution, switching defenders, kickoffs, team plays full run only),
*Pulled* (the line shows only while he is pulled) and *Set pieces* (the restart and two more, at most 20 s); this
guide's project tree, environment section and troubleshooting row. The guide and code comments now describe the
project in neutral terms.

**Negative net worded by xThreat (2026-12-15).** The panel's note, the list's Net tooltip, the About item and
METHODS §5 now say the net is negative **by xThreat value**: the ground covered is worth more xThreat than the ground
opened, even when the pull opened more square meters.

**Gross and net space; new "This play" panel (2026-12-15).** Changes: the actual (signed) value instead of
max(net, 0), a column for both gross and net, the opened/covered split in the panel, and a cleaner right column.
- `score_run` (core.py and 01_pipeline.ipynb) now also returns `created_gross` (space the pull opened, positive part of
  the counterfactual difference) and `created_lost` (ground the pulled defenders now cover); gross − lost = `created`.
- `scripts/add_gross_space.py [--quick]` fills both for existing results without a rescore: it scores each credited
  movement again (about 25 ms each) and checks it reproduces the stored net; writes `data/outputs/space_gross.csv`,
  merged by `loader.merge_gross` (uncredited movements get 0) and copied into `quick_results/` by the export.
- The movement list shows **Gross** and **Net** (whole pitch, signed) instead of the opponent's-half headline; header
  tooltips explain them. The README's figures still use `created_opp_half` (positive net in the opponent's half).
- "This play" is now a two-column table (space opened, space covered, net, usable, peak, prime window, vacated spot,
  ball played) with a red note when the net is negative, and a bulleted checks list. It's written straight into the
  page (`html.Div` + `summary-sink` store, like the legend): dcc.Markdown's HTML parser drops parts of tables. Team-play
  and free-moment summaries, still Markdown, go through `mdLite` in space.js.
- Left and right columns widened (410 px and 350 px) so the seven list columns fit.
- METHODS §5 gives G and L; the About item *Space created* explains gross, covered and net.
Rerun `scripts/add_gross_space.py` then `scripts/export_quick_bundle.py` (which re-saves the showcase plays with the new
panel).

**Net space shown and explained (2026-12-14).** Prompted by a play (Bérenguer, 1925299, 52:48) showed −0.134
xT·m². `created` is the net over the whole pitch (actual minus counterfactual pitch control, value-weighted, at the
movement's end); the headline `created_opp_half` = max(created, 0) × the share in the opponent's half, so it never goes
below 0. The play panel now leads with the headline ("Space created: x in the opponent's half") and adds "Net over the
whole pitch: y", with an explanation when y is negative (the pulled defender ends up covering more dangerous ground
than the spot he left, usually pulled toward his own goal). The *Space created* About item explains the same. The
saved showcase plays carry the panel text, so rerun `python scripts/export_showcase.py`.

**Showcase plays saved ahead (2026-12-14).** A grader-style run: about 6 min from the start to the page (install and
download included) and 5+ min before the first showcase play opened, because the preloader computed the plays on the
grader's machine after loading both matches. Now `scripts/export_showcase.py` (run by `export_quick_bundle.py`)
computes them in the author's environment and saves them to `quick_results/showcase_plays.json.gz`; the dashboard loads them
at start and the preloader only does what's missing, opening match first. Test on a fresh start: showcase plays
opened in 0.4–0.6 s; 4 plays saved in 0.5 MB.

**Preloading and docs for the grader path (2026-12-14).** The dashboard now preloads in the background: every
loaded match's tracking first (so any play a grader picks opens in seconds), then the showcase plays (open in about a
second). New section *The quick view (what a grader runs)* under *Running it* covers the whole path, how to update
it and how to test it; *Setup* updated for the pinned versions and `get_data.py --quick`; `quick_results/README.md`
added. Test (shortened tracking): tracking for both matches ready in 3 s, 4 showcase plays in 40 s, a preloaded
play opened in 0.2–1.1 s.

**Quick bundle without pyarrow (2026-12-14).** A grader-style test failed loading `quick_results/runs.pkl`: pandas 3
stores text with pyarrow when it's installed (it is in the author's environment), and the pickle then needs pyarrow, which a
grader's install doesn't have. `export_quick_bundle.py` now saves text columns, column names and the index as plain
objects, and stops with a message if a saved table still mentions pyarrow. Tested: exported with pyarrow installed,
loaded and checked (all same) without it.

**Legend fix and quick-view check (2026-12-14).** The legend under the pitch is now written straight into the page by
`space.legend` (an `html.Div` plus a `legend-sink` store) instead of through `dcc.Markdown`, whose HTML parser in
current dash versions dropped the swatches' SVG (blank 300x150 boxes, text scattered). New
`scripts/check_quick_bundle.py` loads the full way and the quick way in separate processes and compares every input
the dashboard draws from (versions, pass model, room threshold, movements and their totals, value surface,
expected-position predictions) and the space a few movements create, recomputed from tracking.

**Quick view from saved results (2026-12-14).** The quick view no longer scores anything. A full run ends with
`scripts/export_quick_bundle.py`, which saves the full run's results for the two quick matches into `quick_results/`
(kept in the repository): `runs.pkl`, `passes.csv`, `usable_space.csv` and `validation_runs.pkl` (filtered to the two
matches), `value_surface.pkl` (from all 20 matches' events), `expected_positions.pkl` (the 20-match model cut down to
the league-wide sums plus the two matches' own part, so leave-one-out still works) and `manifest.json`; it also copies
the pass model and room threshold to `models/`. No tracking is saved: that still comes from `get_data.py --quick`.
`loader.init` in quick mode reads `quick_results/` when it exists (`core.QUICK_BUNDLE`), and `run_all.py --quick` then
skips the pipeline and opens the dashboard. `run_all.py --quick --rescore` scores the two matches locally as before
(sets `SPACECREATION_QUICK_LOCAL=1`). The dashboard's note says which. Without a showcase list, quick mode opens with no
Verify filter (credited pulls). The pickles need pandas 3, numpy 2 and scikit-learn 1.7.2, so the requirements now ask
for Python 3.11+ and pandas 3.x. Tested in a fresh venv: no scoring, dashboard up in 7 s, a play in about 2 s (on
shortened test tracking).

**Requirements pinned to the project's versions (2026-12-14).** `requirements.txt` and `pyproject.toml` now ask for numpy
2.x and scikit-learn 1.7.2 exactly (pandas 2–3, Python 3.10–3.13), the versions the models are fitted
with (numpy 2.3.3, scikit-learn 1.7.2, pandas 3.0.1). With the old pins (numpy below 2, scikit-learn below 1.6) a
grader's install couldn't read `models/pass_model.pkl`. Tested in a fresh Python 3.12 venv: install 32 s, quick
pipeline and tests pass, a scikit-learn 1.7.2 pickle in `models/` loads and the dashboard's note says so.

**Quick run for graders (2026-12-14).** `python scripts/run_all.py --quick` is what a grader sees, so:
- Dashboard in quick mode shows only the *Individual movements* tab (Team plays and Blind review stay in the full
  run), hides the About items and Verify options it can't use, and shows a note under the title saying what the quick
  run leaves out (expected positions learned from the other match only; which pass model is in use).
- Showcase plays: `app/showcase.csv` (match_id, player, clock as listed, optional frame_start, note). Quick mode
  opens on that list ("Showcase plays" in the Verify box, in the file's order, in the first play's match). Rows that
  match no movement are printed at start-up. Seeded with the flagged examples from the two quick matches.
- Fitted models in the repository: `models/pass_model.pkl` and `models/room_threshold.json`, copied there by a full
  `run_all.py`; the loader falls back to them when `data/outputs` has none. A pickle saved with different
  numpy/scikit-learn versions can't be read: the dashboard then uses the stand-in and says so.
- `run_all.py --quick` no longer runs notebook 04 (the dashboard doesn't need it).
- `get_data.py --quick`: clones without the large files and pulls only the two quick matches' tracking (about 190 MB
  instead of about 3 GB with `--pose`).

**Results page (2026-12-14).** New `docs/RESULTS.md` holds the full "Does it hold up?" bullets and the "What it
finds" findings (from the earlier README); the README keeps a short summary that links to it.

**README figures (2026-12-14).** The README's figures are now `docs/img/space_map_players.png` (player maps, notebook
04 section 7b) and `docs/img/dashboard.gif` (a hand-recorded 6 s playback of a movement in the dashboard, resized to
1400 px, about 5.5 MB). `space_map.png` (teams) and `dashboard.png` (a screenshot of the whole dashboard) are kept
for reference but not in the README; `docs/img/README.md`
lists them.

**Player maps (2026-12-14).** New `figures.player_maps(core, runs, path, top=12, min_minutes=90, players=None)`:
the team space map drawn per player, for the README's player-level figure. League map on the left; one map per player
on the right for the `top` players by space created per 30 min with the ball (at least `min_minutes`), or the ids in
`players` in that order. Each map is the player's space against the league (orange more, purple less); captions give
team, listed position, matches, volume against the average player (league space per player-minute with the ball, all
players counted) and the lane he leans toward. Returns (fig, table of drawn players, table of every eligible player).
Notebook 04 section 7b draws it (`PLAYER_IDS`, `TOP_PLAYERS`), writes `outputs/zones/space_map_players.csv`, and with
all matches loaded copies it to `docs/img/space_map_players.png`. `space_maps` (teams/defenses) is unchanged.

**Final review (2026-12-14).** 310 cases on v_final, all answered yes/no, every credited defender shown; full write-up
in `docs/FINAL_REVIEW.md`, README "By eye" bullet and METHODS §9 updated. Random draws (140 credited, 124 not):
really pulled 78.6% (71.1–84.6), right attacker 80.0% (72.6–85.8), both 67.1%, no other defender missed 95.7%, contours
92.1%, suggestion 98.6%, contested call 98.6%; uncredited: no missed pull 91.1%, real run 78.2%. Carries 91% / 88%
against off-ball runs 73% / 74% (really pulled / right attacker). Notes: another attacker pulled him (20), minimal pull
or defender doing his job (17), another defender also pulled (14), tracking back or moving with the play (15),
kickoffs (4; not treated as set pieces), possession tagging (15), tracking (12). About 10 points lower than
development, mostly because there were no "unsure" answers this time.

**Feature importance (2026-12-14).** `scripts/dev/feature_importance.py`: permutation importance for the two pass models,
held out by match (5 folds; each input shuffled 5 times on the left-out matches). Pass success is scored by AUC on
held-out real passes, played by AUC on held-out options, with the comparison inputs (`reach`, `reach_gap`, `xt_gap`)
built as `fit_pass_model.py` builds them. Writes `data/outputs/feature_importance.csv` and
`figures/feature_importance_pass_success.png` / `_played.png` (plain-language labels). Correlated inputs share their
importance; it says how much the model uses an input, not the direction. The rest of the project has no learned
weights to rank: the space model is rules, the expected spot depends on the ball's position, the keep curve on room.

The full run (v_final, 48,274 options, 16,054 passes). Pass success leans on the pass's path (nearest defender to it
+0.015 AUC, defenders in it +0.012, defender's time to it, defenders near it), the forward distance (+0.011) and the
nearest defender to the spot (+0.009). Played leans on the nearest defender to the ball (+0.026), to the spot, the
receiver's speed, the forward and sideways distance, the chance it arrives and the receiver's lead at the spot; the
comparison with the best other option adds little (+0.002, +0.000). **Finding:** `recv_dist`, `recv_closing`,
`turn_deg` and `t_run` show exactly zero in both models: SkillCorner's options are passes to where each teammate
stands, so in training they are constant (distance 0) and the trees never split on them. In the dashboard (spots ahead
of a runner) they change nothing; runners still get different numbers through the spot, path and timing inputs and
through free room. Documented as a limitation in METHODS.md and the About text corrected; the fix (train on real passes
to where the ball went) is for after the submission.

**docs/METHODS.md (2026-12-10).** The model written out as equations, every constant as the code has it: player
influence and pitch control (Fernández & Bornn 2018), value and reach, the leave-one-match-out expected spot with the
start offset, the stand-out and pull tests, the counterfactual space and its opponent's-half share, arrival times,
margins and free room, the two pass models, suggestion quality and usable space, and the review. Math is GitHub
Markdown ($…$, $$…$$). The README (the author's own wording) can link it in one line.

**v_final (2026-12-10).** Everything is rerun as `PIPELINE_VERSION = "v_final"` before the final review, for
completeness. Nothing in movement detection or scoring (score_run) changed after v11 (`OTHER_PULL_RULE` is off), so
the movements, credited defenders and space numbers should come out identical; `scripts/dev/compare_versions.py v11
v_final` checks that match by match. What does change: anything computed by the current pass and room models
(suggestions, usable space, which `score_usable.py` recomputes) and everything labeled with the version (results files,
review sets, the usable-space file, the start-up cache). Order: extract_core, rescore in 01_pipeline, run_all
(pass model, room threshold, usable space), compare_versions, count_examples, then draw the final 300.

**Final review format (2026-12-10).** The final review shows every credited defender (as in set 18), one set of
300 drawn and graded as usual, avoiding "unsure". The set-size box now goes to 400 (was 200). Report the tally's
"random draws only" column (the "top" draws, about 10%, are picked for their space).

**Set 18 and checklist 2 so far (2026-12-10).** Set 18 (every credited defender shown): credited 18 — really pulled
12 of 14 (R21: one of three defenders not drawn; R25), right attacker 17 of 17, contours 16 of 17 (R25), suggestion
and contested call 18 of 18; not credited 12 — no missed pulls (11 of 11), real runs 8 of 8 (4 unsure). Sets 15–18
together (120 cases; 95% intervals): credited real runs 59 of 59, really pulled 46 of 51 (90.2%, 79.0–95.7), right
attacker 52 of 57 (91.2%, 81.1–96.2), no extra defender missed 68 of 68, contours 61 of 62, suggestion 68 of 68,
contested call 67 of 67; uncredited: no missed pull 49 of 50 (98.0%), real runs 35 of 43 (81.4%, mostly before the
stand-out rule). Unsure answers are the main drag on sample size ("not sure if this is a real run": 9 in set 18).
Note: from set 18, "really pulled" covers every marked defender, so one wrong defender among three makes the case "no":
stricter than sets 15–17 (one defender), so keep one format for the final review.

**The pull line only while the mover is pulling (2026-12-10).** Review set 17 (R26): a line jumping to another player
(the one on the ball) is confusing. `space.js` now draws the dotted mover-to-defender line only on frames where the
per-frame attribution says a considered mover is pulling him (`kind == "pulled"`); "pressing the ball", "didn't
track back" and "nobody nearby" draw no line, so the line appears while the pull is on and disappears when it stops.
Display only: the credit is still decided once over the whole movement; hovering the defender's circle still says
which case it is.

**Every credited defender shown again; no questions before the reveal (2026-12-10).** Show every defender the
movement is credited with, which makes "missed defender" useful on credited cases again; and don't show the grayed-out
questions before the reveal, since which questions a case gets gives away whether the model credits it.
`review.PER_DEFENDER = False`: new sets have no `defender_id` and list the credited defenders in a `defenders` column,
named in the reveal text; the dashboard draws all of them (as for set 10 and earlier). The pull questions are worded
for several ("every marked defender", "each of them", "their pulls"); old wording in `questions.json` is replaced on
load, answers kept, and `missed_defender` is asked on every case. Before the reveal the panel shows only "Reveal the
model to answer." (`review_panel`). Pull-level checks (`check_pull_and_run.py`) only use sets that mark one defender.

Set 17 (checklist 2, one defender per case): credited 17 — really pulled 15 of 15 (2 unsure), pulled by this
movement 16 of 17 (R26), contours, suggestion and contested call 17 of 17; not credited 13 — real runs 12 of 12, one
missed pull (R25). Data issues 4 (R01 ball out before the window ends; R04, R08 clearances taken as possession; R26).
R26: the movement's credit is decided once, at its end, over the whole movement; the line is redrawn every frame
between the runner and whoever has the ball, so once blue 23 had the ball and red 19 closed on him the line went to
blue 23. R29 noted as a great example.

**"Missed defender" stays on every case (2026-12-10).** With one pulled defender per case the question
matters little on credited cases, so the checklist is left as it is.

**No single-frame windows (2026-12-10).** After sets 13 and 16 (start, peak, pass and prime on the same frame):
`loader.add_live_window` puts `live_s` on every movement at load (seconds from its start to his team's next pass;
also added to an older start-up cache), and `loader.long_enough` drops those under `MIN_LIVE_S` (0.3 s) from the
dashboard's movement list (`plays_for`, not the verify filters) and the review draws (`review.new_set`);
`count_examples.py` reports how many and sizes the review pool without them. Scoring and totals are unchanged.
Pool before (v11): 4.4% of reviewable movements under 0.3 s; every case the reviewer called "single frame" or "really short"
was at 0.1 s or less. Earlier he had kept them (a 0.5 s floor, 2026-12-09); this is the narrower version.

Check results (v11, 180 reviewed cases, 2026-12-10): no pull measure separates the answers. Against "was it this
movement that pulled him?" (91 yes, 11 no) the wrong-attacker cases moved *more* (absolute 17.5 m against 12.8 m;
beyond the team's shift 7.2 m against 5.7 m) and the line points to the runner just as often (median 0.9 both).
Against "really pulled out of position" (19 yes, 3 no) every floor removes yes answers first. So: no minimum pull,
no attribution rule; pulls credited to the wrong attacker (11 of 102 decided per-defender answers, 10.8%) stay a
known limitation. Runs: 0 of 29 credited movements answered "not a real run".

**Set 16 and two more pull measures (2026-12-09).** Set 16 (checklist 2, after the stand-out rule): credited 17 —
real run 16 of 16, really pulled 13 of 13 (4 unsure), pulled by this movement 9 of 13 (R04, R13, R16, R28 by another
attacker), contours 16 of 16, suggestion 17 of 17, contested call 16 of 16; not credited 13 — no missed pulls, and
only 1 of 10 decided not a real run (set 15: 7 of 13), so the stand-out rule did its job. R04 (blue 2 credited
though he hardly moved): the pull test measures his movement *relative to his team's shift*, so a defender who stands
still while his team moves looks "moved". `check_pull_and_run.py` now also measures `abs_move_m` (how far he
actually moved) and `runner_share` (of the frames from start to end, the share where `attribute_pull` puts the pull
on this runner rather than the ball, "didn't track back" or nobody), and checks every pull measure against
`dragged_correct` from all per-defender sets as well as `pull_real`. R09: drawings stop at the team's next pass by
design (the space is measured up to the pass); a pass early in a movement leaves a short window.

**Load time in the log (2026-12-09).** `app/dashboard.py` notes the time it starts (`T_START`) and prints two lines:
"Server ready after X s; waiting for the browser" just before the server starts, and, once, "Dashboard loaded in X s
(m min s s) from start to the first page request" just before the first `GET /_dash-layout` line (a Flask
`before_request` hook).

**Only movements that stand out are runs (2026-12-09).** `core.STAND_OUT_ONLY` (on): a movement that fails the
`abnormal` test (3 m beyond his team's shift and 2 m ahead of it) isn't a run. It is left out of the dashboard's
movement list (`plays_for`; the SkillCorner verify filters still show everything) and of the review draws
(`review.new_set`), and `count_examples.py` reports how many. Scoring is unchanged: the test already kept these from
earning credit, and `abnormal` is saved for every movement, so no rescore. Test matches: 11% of movements (216 of
2,544, before the set-piece and unsettled filters).

**Minimum pull and run test: the check (2026-12-09).** Question: would a minimum distance pulled help? The reviews also show false-positive
runs that only follow the play. `check_pull_and_run.py` (nothing changes) measures, at the end of each movement as
score_run does: for every credited pull, `off_spot_m` (distance from his expected spot, start offset carried; scoring
needs `DRAG_MIN_DEV` 1.5 m), `growth_m` (further from his spot than at the start; `DEV_GROWTH_MIN` 1 m) and
`own_move_m` (beyond his team's shift; `DRAG_MIN_DISP` 1.5 m); for every reviewed movement, `rel_move_m` and `ahead_m`
(the `ABNORMAL_*` test, 3 m and 2 m), distance, speed and SkillCorner's run tag. Against the checklist-2 answers
(`pull_real`, `run_real`) it prints each measure's median for yes and no, and for a range of floors how many yes and
no answers each removes and what share of credited pulls / movements. Set 15 so far: none of the 13 credited
movements was answered "not a real run"; all 7 non-runs were uncredited, so the abnormal test already keeps
following-the-play movements from being credited.

The v11 run (30 checklist-2 cases). Pull size: the "not really pulled" answers sit *further* from their expected
spot (median 10.9 m against 4.1 m for yes) and grew more (3.6 m against 1.4 m); any floor removes more yes than no
(off-spot under 3 m: 3 of 6 yes, 0 of 3 no). So the false positives aren't small pulls: the defender is far from the
spot the model expects yet, as the reviewer judges it, in a sensible position, which points at the expected spot (or at what
"out of position" means), not at a minimum distance. Only 9 decided answers: no floor set. Run test: the non-runs are
the movements that don't stand out from the team's shift (rel_move_m median 2.5 m against 7.3 m; under 3 m removes 5
of 7 no and 2 of 19 yes; ahead_m under 3 m the same), which is the existing `abnormal` test; none of the 10,614
credited movements falls under it, so it only decides which movements are listed and drawn as uncredited.

**Set 15, the first on checklist 2 (2026-12-09).** 17 credited, 13 not. Credited: real run 13 of 13 decided, marked
defender really pulled out of position 6 of 9 (R07, R21, R27 no; 8 unsure), pulled by this movement 10 of 10,
contours 12 of 12, suggestion and contested call 16 of 16, no missed defenders. Not credited: no false negatives
(0 of 13), but 7 of 13 aren't real runs (tracking back, following the play), so the run detector lets in many
movements the model then rightly credits nothing for. The theme in the notes: "minimal pull out of position, minimal
space" (R07, R12, R22, R27) and "in the spot he should be" (R19, R21): credited pulls that leave the defender in a
reasonable position. Wording: the no-contours notice and the reveal now say "pulling a defender out of position".

**Review checklist 2: false positives and false negatives (2026-12-09).** Drop the questions answered before
the reveal (not useful for validation), ask about false positives and false negatives, draw movements the model
didn't credit, and start the list of reviewed plays over. `review.DEFAULT_QUESTIONS` (all after the reveal; `applies`:
credited, uncredited or all): `run_real` (all), `pull_real`, `dragged_correct` (now "was it this movement that pulled
him"), `missed_defender` (all: for an uncredited movement it is the false negative), `space_correct`,
`suggestion_sensible`, `contested_correct` (credited), `data_issue` (all). An old `questions.json` (no `applies`) is
replaced once, keeping any custom questions, and `reset_history` writes `reviews/fresh_since.txt`: sets drawn before
it no longer block repeats (their answers stay). `credited(case)` (a marked defender, or n_dragged > 0 for older
sets) and `applies(q, case)` decide which questions a case shows; `status` and `tally` count only those. The tally adds
"False positives and false negatives": marked defender not really pulled, pulled by someone else (of real pulls),
credited movement not a real run, uncredited movement that did pull a defender, credited movement that pulled another
defender too; each for all cases and for random draws only. With uncredited movements (now ticked by default),
`STRATA` = top 10%, random credited 45%, random not credited 40%, low data quality 5%. Dashboard: no blind
questions or blind button, the play still opens with the model hidden; one *Model right* button; new questions pick
which cases they apply to.

Set 14 (checklist 1, the last one; after-reveal answers only): 21 credited, 9 not. Credited: marked
defender pulled by this movement 16 of 20 decided (R04, R05, R06, R19 by another attacker; all four random draws:
4 of 12 random credited cases), contours, suggestion and contested call 21 of 21, no missed defender. Not credited:
1 of 9 pulled a defender the model missed (R02, red 23). R19's line moving to red 28 later: an individual play's line
(`pull_credit`) only weighs the runner and the player on the ball, so once red 28 has the ball and the defender closes
on him, the line goes to red 28; the movement's credit was decided at the end of the movement, before that.

**Clock labels without the period (2026-12-09).** The clock alone tells the half. `core.match_clock`, the
review's `event_clock`, the dashboard's `clock_of` and `clock_ff` now give "18:04" (and "61:45:07" with frames) instead
of "P1 18:04". The data never had a "P": it stores `period` as 1 or 2. *Go to a moment* reads a bare clock as the
first half under 45:00 and the second from 45:00 on; typing the old "P1 47:10" still reaches first-half stoppage time.
Earlier review sets keep the clocks they were saved with.

**Set 13 (2026-12-09, after the pass-feature and room refits).** 30 cases: real, pulled and opened 100% of decided
(9 unsure each), data issue 10.7% (R18, R25, R30 tracking; R29 tagging), marked defender 95.5% (R22 wrong; R10, R11
unsure: "pulled by someone else"), missed 0%, contours, suggestion and contested call 100%. No identical numbers
reported. Two themes: windows too short to judge (R09 "really short timeframe", R15 "single frame") and pulls or space
too small to matter (R21, R23). `check_short_small.py` measures both over the pool (live window = movement start to
his team's next pass; space = created_opp_half) and lists the review cases whose notes say short or small, to set a
floor for the pool. Misattributed pulls (sets 11–13: R13, R27; R23; R10, R11, R22) are now the most frequent model
error; `check_other_pulls.py --movers-only` retests the rejected rule with only teammates making their own detected
movement at the same time as candidates (test matches: 3.2% of credits flagged, against 6.4% with every teammate).

Results on all 20 matches (2026-12-09). `--movers-only`: flags 17.6% of credited pulls; of 112 decided review
cases it catches 2 of 3 marked wrong (R27, R22; not R13) but takes 22 of 109 marked right. Rejected like the first
version: when several attackers move together, direction and closeness can't say which one pulled him. Misattributed
pulls stay a known limitation (3 wrong of 112 decided, 2.7%, plus some unsure). `check_short_small.py`: pool 3,232;
live window median 2.7 s, under 0.5 s 6.9% (222), under 1 s 14.1%; space median 0.026, under 0.005 16.8%. Four of
the six cases the reviewer called short or small have live windows of 0.1 s or less (R24 set 9, R09, R15, R23); the two tiny
spaces (R09, R23) are among them, so a live-window floor covers both themes and a space floor isn't needed.

**Pass models that tell runners apart (2026-12-09).** Requirement: no two players should show the same number. New
`PASS_FEATURES` (both models): `recv_dist` (receiver to spot), `t_run` (his time there, turn included),
`recv_closing` (his speed toward the spot), `timing` (ball arrival minus his: who waits for whom),
`def_closing_ball` (the fastest defender within `PASSER_PRESSURE_M` 10 m closing on the ball: pressure on the passer),
`spot_wide` (|y|; before, only the sideways distance from the ball was known) and `xt_gain` (xThreat at the spot minus
at the ball, `value_at(ctx)`). The played model also gets `CHOICE_EXTRA`: `reach` (the success trees' raw output,
`pass_reach_raw`), `reach_gap` and `xt_gap` (this option minus the best of the passer's *other* options at that moment).
In training the other options are SkillCorner's listed options for the same possession (held-out reach); in the
dashboard, `pass_options` builds the same set each frame (a pass to where each teammate is now; one batched model call,
~8 ms). `pass_risk(..., value_fn, others)`; `features_only=True` skips the models. Monotone: farther, later and a
pressed passer are harder; running toward it and a better option than the others are easier. Models keep their own
feature lists (`PASS_MODEL_FEATURES`, `CHOICE_FEATURES`, set by the loader), so an older `pass_model.pkl` still works
until refitted. `fit_pass_model.py` refits the old feature set alongside and reports both AUCs and a new table: the
share of pairs of options at the same moment whose shown percentage is identical (test matches: attempted 28.7% →
0.8%; at the space's peak, top-five runner pairs with the same attempted 114 of 240 → 8). `--per-match` now samples
whole moments.

Free room changed again with it: every cell of the team's free patch (control ≥ 0.5, no defender within 3 m) counts
by the runner's chance of getting there first, instead of only the cells he wins. A runner who is far away now has a
little room, not 0, so two such runners no longer tie at 0 m². Ties left: when the spot has no free patch at all (0 m²
for everyone sent there), and the spot-level numbers (*Control*, the *free right now* area of *Long run*), which are
the same for runners sent to the same spot.

Refits on all 20 matches (2026-12-09): pass success AUC 0.867 on real passes, the same as with the old
features (Brier 0.101 against 0.100 before calibration): the new features neither help nor hurt accuracy. Played model
AUC 0.634 (0.629 with the old features); `PLAYED_MIN_P` 0.20 now marks 10.4% of options, played 18.0% of the time. The
report's tie table counts SkillCorner's options (each teammate where he is), where identical shown numbers were
already rare (reach 3.1% → 2.8%, attempted 0.3% → 0.3%); the dashboard's case, runners sent to the same spot, is
the test-match check above (114 → 8 of 240). Room with the weighted rule: 300 passes, ROOM_MIN_M2 4 m², kept 38%
under 10 m² against about 74% above; 31% of top suggestions at the space peak are now tight (31% with no free
patch next to the spot at all), against 20% with the first own-room rule. The first own-room fit (2026-12-09, the version before this one): 300
passes, ROOM_MIN_M2 6 m², kept 41% at 0–10 m² against 55–84% above; refit with this version.

**Set 12, first half, and each runner's own room (2026-12-08).** 15 of 30 cases answered: real, pulled and opened
100% of decided but 7 of 15 unsure, marked defender 100% (4 unsure), missed 0%, contours, suggestion and contested call
100%, one data issue (R26 tagging). Notes: "running with the play" (R19, R22, R27, R29, and R23's runner); R18
offside players who could have checked back onside and made the run; R23 the pull came from another player.

Reported: clicking the verdicts of two runners gave the same free room (4 m²), the same "possession held" and the
same "attempted" rate. The room was the cause: `free_room` measured the *team's* free patch around a spot (team pitch
control ≥ 0.5, no defender within 3 m), so any two runners sent to the same spot, or to spots touching the same
patch, got the same room and so the same keep chance (on the test matches 73% of top-five runner pairs at the
space's peak). Now `free_room(..., margin=...)` measures the runner's own room: the patch around the spot that *he*
reaches before any defender (`receiver_margin`: the quickest defender's arrival minus his), clear of defenders now,
each cell counted by how clearly he gets there first (1 / (1 + exp(−margin / ARRIVAL_SIGMA)): half for a dead heat).
`find_beneficiary` uses it everywhere (`room_c(r, c)`, pockets, the lead pass), and room is kept to one decimal. On
the test matches no two runners with any room share a value now; the ties left are runners with none (0 m², and then
the same keep chance, as they should). The "free right now" area used for the *Long run* wording stays a property of
the spot. `fit_room_threshold.py` measures the receiver's own room at real passes (passes without a tracked receiver
are skipped), so ROOM_MIN_M2 and the keep curve must be refitted, and `score_usable.py` rerun. `run_scene` now also
returns `V`. No rescore of movements: suggestions only (the saved suggestion columns follow at the final rescore).

The *Pass attempted* rate differs between runners by a median of 0.05 points on the test matches, so at one decimal
about half the pairs read the same. The numbers are not copied: the played model (AUC 0.63) mostly sees the pass
(where it goes from the passer) and hardly the receiver. Not changed yet; see the reply of 2026-12-08 for options.

**Set 11 (v11, first per-defender set).** 30 cases: real 100% (8 unsure), pulled 100% (10 unsure), opened space 100%
(11 unsure), data issue 3.6% (R04: a player jumping around), marked defender right 92.3% (2 no, 4 unsure), missed 0%,
contours 100% (4 unsure), suggestion 100%, contested 100%. R29 and R30: "great example". What the notes changed:

| Theme | Cases | Change |
|---|---|---|
| Defender pulled by another attacker, not the credited mover | R13 (blue 10, not blue 55), R27 (blue 10, not carrier blue 8) | `OTHER_PULL_RULE` (off until the next rescore) and `scripts/dev/check_other_pulls.py` |
| Clip ends before the pass | R24 (a 0.8 s movement) | `PASS_SHOW_S` 2 → 4 s; a note above the pitch when the next pass is still after the clip |
| Pass tighter than shown | R15 ("not a big deal") | not changed: one case; the fitted room threshold stays |
| Tracking or tagging | R04, R08, R28 | not changed: data |

`OTHER_PULL_RULE`: in scoring, `attribute_pull` also tests every other attacking outfield player (not the mover, not
the player on the ball). If one who moved at least `OTHER_MIN_MOVE_M` (2 m) beyond his team's shift explains the
defender's movement `OTHER_PULL_MARGIN` (1.25) times better than the mover does (same score: direction lined up ×
closeness), the result is `"other"` and the defender isn't credited to this movement. It changes what scoring saves, so
it is off until the next rescore: run `python scripts/dev/check_other_pulls.py` first. Without rescoring, it flags every
saved credit the rule would take away and compares the flags with the `dragged_correct` answers of every saved review
set from the same pipeline version (`--margin`, `--min-move` to try other values). On the two test matches it flags
6.4% of credits. If it removes the credits marked wrong without many marked right, set `OTHER_PULL_RULE = True` and
`PIPELINE_VERSION = "v12"` in the notebook and rescore.

Result on the full data (v11, 2026-12-07): of 79 decided review cases it flagged 1 of the 2 marked wrong (R27, not R13)
and 20 of the 77 marked right (8 of 24 in the per-defender set 11, including R29, a "great example"). It takes far
more right credits than wrong ones, so `OTHER_PULL_RULE` stays off. A pull that a different attacker caused
(set 11 R13, R27: about 8% of decided per-defender cases) is listed as a known limitation instead.

**Pass verdict tooltip (2026-12-07).** Clicking a verdict in the teammates table opens a short explanation for that
runner, one per verdict (Open, Contested, Little room, Long run, Rarely tried, Against his run), quoting his numbers
and the cutoffs the dashboard loaded (`thresholds()` sends `PASS_OPEN_P`, `PLAYED_MIN_P` and
`PASSER_TURN_CONTEST_DEG` as `thr` with every play). It opens to the left of the verdict so it never covers the others;
a click elsewhere or Esc closes it. The *Free room* header now reads "Free room he has once the pass reaches him:
opened space around his spot that his team gets to first, clear of defenders (m²)". Free room uses pitch control (who
gets there first) and defenders' current distance (3 m), so "once the pass reaches him" is an approximation of the
arrival moment, not a forecast of where defenders will be.

**Teammates table, final layout (2026-12-07).** The drop-down details are gone: the row says enough. Columns: #,
Teammate, Share, Time to reach, First, Control, Pass reaches, Pass attempted, Free room, Possession held, Pass verdict
(two-line headers, tooltips). Clicking a name still selects that runner (row highlighted, his arrow and star on the
pitch, the hover follows him); the same name again goes back to the best projected runner. `detailsHtml` is no longer
called.

**Teammates table columns (2026-12-07).** *Where teammates should go at this moment* now shows, per runner: Share,
To reach, First (gets there before every defender), Reaches (pass-success model), Attempted (played model), Free room
(m²), Kept (keep chance with that room), Control, and Pass: a pill with the call (Open, Contested, Little room, Long
run, Rarely tried, Against his run; `statusOf` in `space.js`, same order as the details). Headers have tooltips. Other
pockets' runners carry their room and keep chance too (`found_pockets` risk).

**Smooth calibration (2026-12-07).** Both models were calibrated with isotonic regression, a staircase: every raw
chance on one step came out as the same number, so different runners (and the same runner across frames) showed
identical percentages. They now use `loader.SmoothCalibrator` (logistic on the log-odds, Platt scaling): smooth and
increasing, so every pass gets its own number. The report keeps a row with the isotonic version for comparison. On the
test matches it gives every runner his own chance (e.g. 80.8%, 88.0%, 94.4%, 85.7%, 86.6% where isotonic gave 88.6%
four times). Runners sent to the same spot still get similar chances (the ball's path is the same; only the
receiver's turn, speed and race differ). After refitting, recheck the `PLAYED_MIN_P` table: the spread of the played
chances changes with the calibration. Full refit (2026-12-07): pass model AUC 0.867 smooth vs 0.865 isotonic, Brier 0.099
both; played model AUC 0.629; at `PLAYED_MIN_P` 0.20, 8.8% of options fall below (played 17.8% against 31.4% on
average), so the cutoff stays.

**Choosing a runner (2026-12-07).** The pitch shows one runner at a time: the best projected runner by default, or
the one selected. Clicking a star, an attacker or a name in *Where teammates should go at this moment* selects him: his
arrow and star lead, hovering over the space describes his pass (the contours keep their default look, so they never
fade away for a weak option), and his
row in the table opens with the full details (the old details box under the pitch is gone). Clicking the space, the
same name again, pressing Play or opening another play goes back to the best runner (stores `selected` and `expanded`;
`select` in `space.js` for pitch clicks, a document listener with `dash_clientside.set_props` for the table). By
default each pocket of space describes its own best pass, except the pocket holding the star, which always describes
the star's runner (it used to show the pocket's own pick, e.g. Barnett beside a Jovanovic star). Hover text is two
lines: "similar passes reach X x.x% of the time" and "similar passes are attempted x.x% of the time". The purple
"where the clicked attacker gets first" area is gone (`reach_for` is no longer called). The About section is built from
`ABOUT_ITEMS`, shown alphabetically, each item with an anchor (`about-<slug>`); links from the details (pass-success
model, played model) open it, scroll to that item and flash it. Items are named for what they are (*Pass-success
model*, *Played model*, *Room to receive*); "contested" stays in their text.

**Start-up screen.** While the matches load, a splash screen shows a small pitch: an attacker runs, his defender is
pulled after him from his expected spot (dashed circle) and the space opens. It is in `app.index_string`
(`dashboard.py`), styled in `style.css` (`#splash`, `.sp-*`) and faded out by `assets/splash.js` once the app has
rendered and a list has rows (at least 1.2 s, at most 25 s). Purely cosmetic; delete the `#splash` block to remove it.
Most of the wait is before the dashboard can answer at all (loading results), so `python app/dashboard.py` first
starts `app/splash_server.py` (standard library only) on the dashboard's port, opens it in the browser and shows the
same animation with a seconds counter and a note that loading can take about a minute. The page asks `/_dash-layout` every half second (the loading server answers
503); just before `app.run` the loading server stops, the dashboard takes the port, and the page reloads into it.
`--no-browser` skips opening the browser, `--no-splash` skips the loading page. Not started in the debug reloader's
child process.

**Faster start-up.** Most of the start was `loader.init` reading every match's Dynamic Events CSV three times (once for
the events, again for the set-piece windows and the possession spells) and rebuilding the set-piece and settled flags.
Now each match's events are read once per session (`_memo_events`), and everything `init` loads (events, match info,
phases, players, value surface, expected positions, movements with their flags, passes) is saved to
`data/cache/startup_<key>.pkl` after a full load and read back on the next start (`STARTUP_CACHE`). The key covers the
pipeline version, the matches, the time stamps of every input file and of `loader.py`/`core.py`, and the set-piece
settings, so any change brings a fresh load; the two newest files are kept. On the test copy: 1.9 s → 1.1 s cold,
0.2 s cached, identical flags. The first start after an update is a full load (and writes the file).

**Played model ("rarely tried", after set 9).** The pass-success model says whether a pass arrives *if it is played*;
it learned from passes players chose, so for a pass nobody would try it extrapolates. A second model in
`fit_pass_model.py` (gradient-boosted classifier, same features and monotone constraints, cross-fitted by match,
isotonic-calibrated) is fitted to SkillCorner's `targeted` flag: of each possession's passing options, which one was
played. `core.pass_played` gives the chance for any spot; `pass_risk` returns `p_played` and `rare` (below
`PLAYED_MIN_P` = 0.20). A rare pass counts as contested and is drawn like little free room (very thin dashed
contours): the call is that a pass nobody tries is worth no more than one with no room to receive. The details box
always shows "Players choose a pass like this about X% of the time". Not used in the ranking. Guard: it only marks
passes rare when its held-out AUC (saved as `choice_auc`, loaded into `CHOICE_AUC`) reaches `CHOICE_MIN_AUC` 0.60;
otherwise it is shown but contests nothing. The report's *Played model* section gives the AUC, a calibration table
and a threshold table for `PLAYED_MIN_P`. On the two test matches (1,849 options) it could not tell played from not
(AUC 0.50), so the full fit decides. Full fit (2026-12-06, 48,274 options, 31.4% played): AUC 0.629, so it is active.
Its predictions are compressed (most options sit at 20–45%), so at 0.15 it would flag 0.4% of options; `PLAYED_MIN_P`
is 0.20: 6.2% of options fall below, and they were played 16.5% of the time, about half the average. Its calibration
table is in-sample (the isotonic step is fitted to the same held-out predictions), so read it for the spread, not as
a check. A model comparing each option with the passer's other options would do better (choices are relative). Rerun `fit_pass_model.py` (no rescore), then `score_usable.py` is unchanged.

**Dashboard pass (2026-12-06, review notes).**
- Hover over a star or its space shows one line ("pass to X works ~72.4%"); clicking either opens the full details
  under the pitch (the same box for both), closed with the x. The details give the opened space inside the contours
  around that spot (m², counted from the drawn contour grid) as well as the free room.
- *Long run onto it*: when a suggestion is tight but the space around the spot is free of defenders now (≥ 20 m²
  without the attacking-control condition, `free_now_m2`), it is worded as a long run instead of little free room;
  the computation is unchanged.
- Wording: "the pass reaches X about 61.0% of the time"; "about N m²" (not "only"); the verdict's bold part is
  highlighted; "pass-success model" links to the About section, which is rewritten for the current dashboard.
- Every percentage shows one decimal (dashboard, star details, tables, review results, figure captions).
- The pitch keeps its shape (`aspect-ratio` on `.pitch`), so browser zoom scales it instead of squashing it.
- The game id follows the play title in small gray type; the match picker is disabled in the Blind review tab; the
  list spinner is hidden there (it used to sit under the tabs on start-up); Previous/Next gray out at the first and
  last case; the Go-to-a-moment tick shows the typed clock.
- Team names come from SkillCorner's match files: team 1803 is Western United (Ibusuki, Garuccio, Ruhs, Walatee in
  2024/25), team 2902 is Western Sydney Wanderers (Kraev, Sapsford).

**Comparing the opened-space options (after set 8, review notes).** The quality of a pass into a spot is now the
chance it works (pass model) x the chance the team keeps the ball given the free room there (`keep_chance`: the
isotonic kept-rate-by-room curve from `fit_room_threshold.py`, saved as `keep_x`/`keep_y` in `room_threshold.json`;
`ROOM_KEEP_X`/`ROOM_KEEP_Y` hold the first fit as defaults). It is used three ways, weighted by `W_ROOM` (1; 0 turns
room off):
- **Spot:** within a teammate's area the spot is the best cell x quality (was cell x pass chance).
- **Runner:** teammates rank by benefit x quality at their spot (team plays too, which used to rank by benefit only).
- **Pocket:** each separate pocket of opened space is worth its threat-weighted space x the quality of the best pass
  into it (`pocket_quality`); the best pocket takes the main suggestion when it beats the current one by
  `POCKET_SWITCH` (10%).

The dashboard draws each pocket's contours in the color and fade of its own pass (thin and dashed with little free
room) instead of every contour taking the main suggestion's style, and hovering over a pocket shows the pass's chance,
the free room, the keep chance and its share of the opened space.

**Usable space (`scripts/score_usable.py`, in `run_all.py` after the room fit).** For every credited movement, at its
space peak: `usable_share` = the sum over pockets of space x quality, over the opened space; `usable_space` =
`created_opp_half` x `usable_share`, so it sits beside the raw number in the same units. Saved to
`data/outputs/usable_space.csv` and merged by `loader.init` (skipped if made for another version). About 0.25 s per
movement (~20 min on 20 matches). On the test sample the usable share has a median of 44%. The raw space stays the
headline measure of what a movement opened; usable space says how much of it a pass could realistically exploit.
On the test sample the room weighting moved 1 of 35 spots and no runners; most peaks have a single pocket.

**Set 8 (v10, little free room live).** 30 cases: real 100%, pulled 100%, opened space 100%, marked defenders 96%,
missed 0%, contours 100%, suggestion 97%, contested call 100% (6 unsure). The room rule held up: R02, R06, R13
right, R26 wrongly called tight. Great examples to keep: R07 (Auckland, Verstraete carry, P1 17:06) and R08 (Auckland
team play, P2 81:14).

| Theme | Cases | Change |
|---|---|---|
| Expected spot off the pitch ("should never happen") | R22 | `on_pitch`: expected spots (with the carried offset) clipped to the pitch; scoring change, next rescore (v11) |
| Wording and look of the room flag | (general) | "little free room"; very thin dashed contours; the label only on hover over the space |
| Pass harder: carrier running away from the pass | R11, R18 (also R10 in set 7) | `PASSER_TURN_CONTEST_DEG` 120°: a pass the running passer (> 2 m/s) has to turn at least this far to play is contested; the star's details say "against his run" |
| Space made by the player on the ball, not the off-ball runner | R20, R27 (attribution in a team play) | not changed (attribution) |
| The space's creator is the realistic receiver | R03 | by design the mover is never his own beneficiary; noted |
| Loose ball, possession tagging, goal kick | R28, R29, R03 | data |
| Short window / quick decision | R02, R12 | kept as is |

These go into **v11**: `on_pitch` changes scoring; the room and against-the-run rules change the saved suggestions.
**Aerial possessions in set-piece windows (`SET_PIECE_REAL_ONLY`, in `loader.py`).** While a corner, free kick or goal
kick is in the air, SkillCorner tags possessions to players it flies over, so the window (which ends after
`SET_PIECE_PASSES` more possessions) could end while the ball was still in the air. Now only real possessions count:
the ball comes down to `AERIAL_MAX_Z_M` (1.8 m) or lower during it (tracking ball height), or it is a header
(`real_possessions`). If a match's tracking has no ball height, every possession counts as before.
`count_examples.py` reports how many fly-over possessions it found; 0 means the height isn't in the data.
`scripts/dev/show_aerial.py` lists the restarts with fly-overs (match, clock, restart type, the players it flew over and
the ball's height, and the window before and now) in seconds; type a clock into the dashboard's clock box to watch one. The flags
are set when the results load, so this takes effect on restart, rescore or not.

Still open for later: a stricter run definition (counter-play dashes over runs with the flow).

**Set 7 (v10).** 30 cases: real 96%, pulled 96%, opened space 96%, marked defenders 96%, missed 0%, contours 88%,
suggestion 96%, contested call 95% (8 unsure). "Already there before the draw" is gone (only R27, a player simply out
of position). Data issues: R26 (wrong team in possession), R30 (ball in the air, not in possession), R25 (tagging
jitter at the start, no effect).

| Theme | Cases | Change |
|---|---|---|
| Small opening, not a realistic pass | R04, R07, R11, R13, R28 | tight-space rule (below) |
| Pass harder than suggested | R10, R12, R18, R20 | not changed: `PASS_OPEN_P` stays 0.70 (a deliberate choice); the room rule catches some |
| Short start-to-pass window (the passer had already chosen) | R08, R11, R15 | kept as is for now (a deliberate choice) |
| Runner choice | R06 (one further ahead), R19, R24 | not changed (the model is consistent; noted) |
| Fantastic example | R29 (Adelaide team play, P1 34:54) | kept for the write-up |

**Tight space (`ROOM_MIN_M2`).** The room at a suggested spot is the free part of the opened space next to it:
cells inside the opened space's outermost contour (`ROOM_FRAC` 0.08 of its peak) that the attack controls (pitch
control ≥ `ROOM_PC` 0.5) with no defender within `DEF_CLEAR_M` (3 m), one connected patch within `ROOM_R_MAX_M`
(12 m); the largest patch touching `ROOM_REACH_M` (3 m) of the spot counts (`free_room`). Below `ROOM_MIN_M2` the
suggestion is contested whatever the pass's chance (a lead pass, with its 10 m free run, never is). The dashboard
calls it *little free room*: its space is drawn with very thin dashed lines, hovering over the space says so, and the
star's details give the room.
`ROOM_MIN_M2` is fitted by `scripts/fit_room_threshold.py` (run by `run_all.py` after the pass model): for every
credited movement whose team's next pass went into the space it opened, the room at the pass's target when it was
played, and whether the team still had the ball 2 s after it arrived. The threshold is the room below which those
passes mostly fail (kept rate under 50%, smoothed to rise with room); if they never do, the room below which they
keep it 10 points less often than the roomier half. Results: `data/outputs/room_threshold.json` (loaded by
`loader.init`), `room_threshold_report.md`, `room_by_pass.csv`. Until it is run, `ROOM_MIN_M2` = 40 m². The report
also says how many of a sample of 400 suggestions it would call tight. Suggestions only: nothing is rescored.

First full fit (2026-12-04, 311 passes into opened space, 61% kept): the break is between no free room and any.
Passes with no free opened room next to the target kept the ball 37% of the time (105 passes); with any room at all,
about 70–75%. So the threshold is effectively "no free room" (under one 4 m² cell); about a third of suggestions fall
there. The first run used a 10-point fallback (16 m²) because a sub-cell threshold was wrongly treated as trivial;
fixed, so the 50% rule stands.

**Set 6 (already out of position).** 31 cases on v9; 17 had no note (good examples, by the rule that a case
without a note is good). The main theme, in 7 cases (R01, R04, R08, R15, R17, R20, R31): the defender was already
where he ended up *before* the movement began, so the movement didn't pull him there.

| Theme | Cases | Change |
|---|---|---|
| Already out of position before the draw | R01, R15, R17, R31 | `EXPECTED_FROM_START`: offset carried from the start (below) |
| Two center backs swapped sides | R20 | same rule: the swap is already in the offset at the start |
| Winger playing the other wing | R04, R08 | `match_roles` (set 5) for whole-match swaps; the offset rule for spells |
| Runner too far, better space elsewhere, wrong runner | R12, R27, R29, R30 | not changed yet (one-offs) |
| Short window | R13 | not changed (one case) |
| Tracking | R19 ball jumps, R26 ghost player | data |

**Where he would have been, from the start of the movement (`EXPECTED_FROM_START`, on).** The counterfactual used
to be the defender's expected spot. Now it is his expected spot *plus the offset he already had when the movement
began* (`start_offset`, capped at `OFFSET_CARRY_MAX_M` = 20 m, wide enough for a center-back swap): if he was 6 m
off his spot before anything happened, the movement is only credited with what it added. A defender still has to end
further from his own spot than he started (`DEV_GROWTH_MIN`), so moving back toward it never counts as being pulled.
This is used everywhere the counterfactual is: scoring (who was pulled, and the space with him back), `run_scene`,
team plays (offset from when the first movement that pulled him began), the pulled-defender circles and the ghost
spots in the dashboard. The team-shape baseline (*conceded*) still uses the plain expected spots. A Hungarian
reassignment of spots within a unit (CB pair) was considered for swaps, but the offset already covers any swap that
happened before the movement, so it wasn't added. Set `EXPECTED_FROM_START = False` for the v9 behavior.

On 600 sampled movements from the two test matches: credits barely move (7.0% → 6.7%: 2 lost, none gained), but
the space credited when a pull stays is about halved (median ratio 0.44), and 4 of 12 cases that would reach the
review pool drop out (2 others come in). That fits the notes: the pull was usually real, the space it was credited
with was not all its own. It changes scoring, so it takes effect at the final rescore (v10); the dashboard's circles
and ghosts use it straight away, but the saved space numbers and contours stay v9 until then.

**Good-play buttons (review tab).** *Good play: fill the blind answers* sets Yes · Yes · Yes · No (real movement,
pulled, opened space, no data issue); *Good play: fill the after-model answers* sets Yes · No · Yes · Yes · Yes
(pulls right, none missed, space right, suggestion sensible, contested call right). Each is live only at its stage
(blind answers lock at the reveal), fills only questions in the checklist, and saves at once like a click.

**Set 5 (v10 suggestions).** 30 cases on v9: real 100%, pulled 100%, marked defenders 100%, missed 7%, contours 100%,
suggestion 100%, contested call 95%. The "unsure" answers carry the theme: 14 of 30 unsure on *opened usable space*
and 9 on the contested call, mostly "a harder pass than suggested" or "not much realistic space". Pooled sets 1–5
(150 cases): real 98%, marked defenders 96%, missed 11%, contours 95%, suggestion 95%, contested call 91%.

| Theme | Cases | Change |
|---|---|---|
| Passes harder than shown, little realistic space | R07, R13, R14, R18, R22, R26, R27 | pass-success model: contested, colors, contour fading |
| Easiest spot for the passer | R17 (arrow to the side of goal), R28 (between two pockets) | spot and runner chosen with the pass's chance of success |
| Play it ahead of the runner | R16, R20 (yes), R21 (too little room) | lead passes, 10 m free run toward goal |
| Listed side vs where he played | R17 (a right back playing left) | `match_roles`: sides swapped when a player clearly played the other side |
| Too much at the end | R21, R22 | `GIF_POST_S` 0.5 s, `PASS_SHOW_S` 2 s |
| Not changed | R01 runner off the pitch, R05 defender drawn to the ball (missed), R09 already in position, R19 and R29 tracking or tagging, R30 (see below) | data or one-offs |

`match_roles` and the pass model change what scoring would save (expected positions for a swapped player, the saved
suggestions), so they take full effect at the final rescore (v10); the dashboard uses both straight away.

**Set 4 (v9 → v10).** v9 held up (see above). What the notes changed:

| Theme | Cases | Change |
|---|---|---|
| Goal kicks still in | R09, R13 | set-piece window starts when the ball goes dead, uses SkillCorner's `_after` tag too, and runs one pass longer |
| Same moment twice in a set | R08/R10/R11, R26/R27 | review sets keep one case per moment (`OVERLAP_GAP_S`) |
| Center-back the right runner | R03 | `CB_FINAL_THIRD_ONLY`: CBs suggested anywhere but the final third |
| Pass or runner a stretch | R02, R05, R07, R22, R28 | long passes harder (`PASS_LONG_M` etc.): count less, read more contested |
| Too much at the end of each play | (general) | viewing window: 1 s either side, the next pass only if within 3 s |
| Window-ends tick | (general) | removed |
| Not changed | R01 throw-in, R05 tracking burst, R06 small pull, R08 unrealistic decision, R20 more space centrally | data, by design, or one-offs |

None of this changes how movements, pulls or space are scored, so `PIPELINE_VERSION` stays v9 and no rescore is
needed now. The saved suggestion columns and `02_validation`'s next-pass test still use the v9 suggestion rules
until the version is bumped to v10 at the final rescore.

**Quick requirements and developer scripts (2026-12-15).** Added `requirements-quick.txt`, the quick view's packages
only (pinned numpy, pandas, scipy, scikit-learn, plus matplotlib, dash, plotly): about 440 MB and 10,700 files against
about 600 MB and 21,800 for `requirements.txt`. The README's quick view installs it; the full project still installs
`requirements.txt`. Tested in a fresh Python 3.12 environment with only those packages: `run_all.py --quick` opens the
dashboard and plays load. The one-off check scripts (`check_*`, `compare_versions`, `count_*`, `feature_importance`,
`show_aerial`, `tidy_in_place`) moved to `scripts/dev/`, listed in `scripts/dev/README.md`; `scripts/` now holds only
what the pipeline and the quick view run. README step 4 shortened ("both players' turns" for the passer's and receiver's turns, both pass-model
features).

**Final results numbers (2026-12-15).** `docs/RESULTS.md` rewritten from the `v_final` outputs
(`validation_scorecard.csv`, `run_comparison/report.md`, `zones/summary.md`). Changes from the earlier draft: standing
still 0% (was 2%); random moments credited with a pull 2% against 24% (was 6% against 22%); SkillCorner runs 2.5×
ordinary movement, which now creates space 7% (was 1.8× and 10%); untagged movements 63% of all space (was 71%);
baselines 7.1 m and 23.3 m; ranking robustness Spearman 0.91–1.00; zones and team/player leaders updated. New section
"What it doesn't show": the suggested teammate does not predict the next pass (11% against 12% by chance), and the
SkillCorner line-flag and dangerous-run checks are not clear differences. README results bullets updated to match
(995 words with code). The pass-model AUC (0.87 against 0.90) comes from `pass_model_report.md` and was not in these
outputs. The scorecard's blind-review row still reads "pending"; the final review's numbers are in FINAL_REVIEW.md.

**Scorecard review row (2026-12-15).** Notebook 02's last scorecard row now carries the final review's rates from
`docs/FINAL_REVIEW.md` (the 264 random cases: defender really pulled 79%, right attacker 80%, space right 92%,
suggestion sensible 99%, missed pull 9%) instead of "pending". `review.tally` is not used for it because it counts the
picked "top" and patchy-tracking cases too. `scripts/dev/update_scorecard_review.py` writes the same row into
scorecards already saved, without rerunning the notebook. RESULTS.md's pass-model line now gives the 16,054 held-out
passes and the Brier scores (0.099 against SkillCorner's 0.084), confirmed from `pass_model_report.md`.

**Quick view re-timed (2026-12-15).** Fresh clone on Windows, no pip cache, with `requirements-quick.txt`: clone 0:07,
environment 0:14, install 3:30 (7:03 with the full requirements), download 0:45, 4:39 before the dashboard starts and
1–2 minutes more to the first play. README now says "about 6 minutes" (was 8).

**Showcase plays as tendencies (2026-12-15).** New `src/spacecreation/tendencies.py` (`showcase_context(core)`), run by
`scripts/showcase_context.py` and by notebook 04's new section 9. For each play in `app/showcase.csv` it reports: the
**pattern** (all league movements of the same shape: carry or off-ball, start lane group wide / half-space / center,
sideways direction inward / outward / straight with a `SIDE_M` = 3 m threshold) with its pull and create-space rates,
center and box shares and negative-net share; the **movement type**'s share of league and team space; the **player**'s
pull and create rates, rank per 30 minutes with the ball (at least 90 minutes), share of his movements with this shape,
where his space opens and his negative-net share; the **teams**' zone indexes (attacking team creating, opponent
conceding) for the lane and depth where the play's space opened; and the play's length percentile against movements of
`LONG_S` = 4 s or more. Set-piece restarts are left out, as in notebook 04. Writes
`data/outputs/zones/showcase_context.md` and `showcase_context.csv`. Tested on the two-match test data; showcase plays
are matched by player and clock within 3 s, as in the dashboard.
The player rank now casts player ids to integers before joining minutes (the first run ranked nobody), prints a
warning when no player reaches `MIN_MINUTES`, and shows each player's minutes with the ball.

**Expected-spot figure from real data (2026-12-15).** New `scripts/expected_spot_figure.py --match <id> --player
"<name>" --clock mm:ss`: for the defender that showcase movement pulled, at the movement's end, it draws every moment
in the other matches where a defender of the same team, role and phase stood with the ball nearby (as the model was
fitted, leave-one-out, offsets from the block centre placed on today's block, shaded by the Gaussian ball-distance
weight), the model's expected spot, his real position, the attacker and the ball. With too little data for his own
team it uses every team's defenders in that role, as the model's fallback chain does, and says so on the figure.
Writes `docs/img/expected_spot_<player>_<clock>.png` (the attacking half only, 940x1055; the caption is printed
for the slide's footnote) for the video's expected-spot slide. Tested on the
two-match test data.

**Wording pass (2026-12-17).** Process wording replaced with neutral descriptions: five entries in this guide
("Requested:", "as requested", a withdrawn-zip note) and the reviewer-facing text in `review.py`,
`check_pull_and_run.py`, `check_other_pulls.py` and `tidy_in_place.py` ("your answers" → "the reviewer's
answers"). The blind-review summary's agreement table now reads "model catches what the reviewer saw | model
credits what the reviewer didn't"; summaries already saved keep their old header until "Update results" is
pressed again. No change to any calculation.

**Tab icon (2026-12-17).** The dashboard and its loading page now show their own browser-tab icon instead of
Dash's default: a small version of the video's "what I set out to answer" diagram (an attacker's run in red, the
pulled defender in blue joined by a dashed line to his expected spot, and the opened space in green).
`app/assets/favicon.svg` (used by current browsers) and `app/assets/favicon.ico` (16–64 px, fallback); the
dashboard's `index_string` links both in place of `{%favicon%}`, and `app/splash_server.py` carries the SVG inline
since it serves only its one page. Browsers cache tab icons: a hard refresh (Ctrl+F5) may be needed to see it.

**README validation figure (2026-12-17).** `scripts/readme_validation_figure.py` writes `docs/img/validation.png`, a
two-panel figure for the README in place of the dashboard GIF: (a) distance from the expected spot for defenders in
normal play against credited pulled defenders, with the team-block and role-average baselines' medians, read from the
cached validation pass (`data/outputs/validation_pass_v_final.pkl`, made by `02_validation.ipynb` Section 2.2) with
the baselines refitted as in Section 2.8; (b) the final blind review's rates over its 264 random draws with 95% Wilson
intervals, from the counts in `docs/FINAL_REVIEW.md`. It prints every number drawn and a caption. Pass `--cache` for
another version's cache.

**Simpler pull detectors on the final review (2026-12-17).** `scripts/compare_detectors.py` (first named `naive_comparison.py`) scores three pull detectors
on the final review's 264 random draws, each movement labelled by the reviewer (credited: `pull_real` or
`missed_defender` yes; uncredited: `missed_defender` yes). Detectors: the model as reviewed; `core.score_run` with
each defender's expected spot replaced by his role's average spot (fitted leaving the match out, from the cached
validation pass); and a rule with no expected spots (the runner is the defender's nearest attacker for at least 40%
of the window and the defender moves at least 3 m in the runner's direction; both values fixed before the run). The
team-block spot is scored too and printed only. Rates (says pulled and right, finds the real pulls, says nobody and
right) are weighted by pool size over cases drawn for credited and uncredited movements, with 95% bootstrap intervals
within each group, and repeated without the ambiguous credited cases (rejected, several marked defenders). It checks
that the rescored model matches the reviewed calls. Writes `data/outputs/detector_comparison_cases.csv`,
`data/outputs/detector_comparison.csv` and `docs/img/validation_compare.png`. `docs/img/README.md` lists both
validation figures; `dashboard.gif` is no longer in the README.
Results (v_final; all 264 cases, weighted; 95% intervals): says pulled and right — model 80.7% (73.6–87.1), role-average
spot 34.5% (25.4–44.7), team-block spot 64.4% (52.3–79.1), follow rule 23.1% (17.8–29.7); finds the real pulls —
62.1% (50.5–77.6), 55.1%, 62.5%, 71.2% (59.0–84.0); says nobody and right — 91.1%, 87.0%, 90.8%, 85.3%; share of
movements flagged — 15.2%, 31.7%, 19.2%, 61.2%. The rescored model matched every reviewed call. Without the 7
ambiguous cases the model's first rate is 85.0%; the others barely move. Off-ball runs carry the gap (says pulled and
right: model 63 of 85, role-average 36 of 72, follow 60 of 141); on carries all three are right on most calls. The
movement-level rate (81%) differs from FINAL_REVIEW.md's 78.6%, which asks whether every marked defender was pulled.
The figure's legend gives each detector's flag rate.
The figure shades the "finds the pulls" row and notes the trade-off on the chart itself (the model's and the follow
rule's flag rates and the follow rule's first rate, filled in from the run), so the README text needs no extra words.

**README figure swap (2026-12-17).** `docs/img/validation_compare.png` replaces `dashboard.gif` and sits under the
Results bullets. The "Better expected positions" bullet now gives the baselines (7.1 m team-block, 23.3 m role
averages), and "By eye" gives the detector comparison (81% against 34% and 23%). The method steps were tightened to
pay for it: 986 words counting everything, 945 without code blocks.

**Feedback round (2026-12-17).** Wording: "naive" is gone from the repo (it reads as naive Bayes); the comparison
script is now `scripts/compare_detectors.py` (first named `naive_comparison.py`; delete the old file), its rule is the
"simple rule", and its outputs are `data/outputs/detector_comparison*.csv`. The `naive_change` column in the results
is an internal name from `notebooks/01_pipeline.ipynb` and is left as it is so saved results still load. New
`docs/MODELS.md` lists every model in plain language (kind, what it is fitted on, how it is checked), linked from the
README. New `scripts/cv_by_match.py` shows the expected spot's leave-one-match-out folds one by one (median error per
held-out match for the model and both baselines; writes `docs/img/cv_by_match.png` and `data/outputs/cv_by_match.csv`).
README: author line with the Trojans Sports Research Lab (TSRL), USC; the clone command uses the public repository;
one sentence on the player map as a deep dive into individual players; the pass-model inputs and the dataset's parts
left to `docs/MODELS.md` and the data section (989 words counting everything, 949 without code blocks).

**Repository check (2026-12-18).** Checked from a fresh clone: README 988 words with two figures, every link and path
in it resolves; all Python compiles; notebooks are valid; the tests pass (3 passed, 1 skipped) in a clean environment
with `requirements-quick.txt` (Python 3.13), and every saved file in `quick_results/` and `models/` loads with the
pinned packages. Ten one-off scripts that moved to `scripts/dev/` also still sit at the top of `scripts/` as older copies (`check_other_pulls`, `check_pass_lane`, `check_pull_and_run`, `check_short_small`, `compare_versions`, `count_examples`, `count_keeper_kicks`, `feature_importance`, `show_aerial`, `tidy_in_place`); they are kept, nothing else refers to them, and `scripts/dev/` holds the current versions. `docs/img/README.md` now names the two
README figures (`space_map_players.png`, `validation_compare.png`) and lists `cv_by_match.png` and the video's
expected-spot picture.
