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
│   └── run_comparison.ipynb   SkillCorner's runs vs our space-creator movements
├── src/spacecreation/
│   ├── core.py                analysis code, generated from space_creation.ipynb (don't edit by hand)
│   └── loader.py              loads the notebook's cached outputs into core
├── app/
│   ├── dashboard.py           the interactive dashboard (Dash + Plotly)
│   └── assets/                drawing and playback in the browser (space.js) and styling (style.css)
├── scripts/
│   ├── get_data.py            downloads the competition data (SkillCorner open data, optional pose)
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

**4. Dashboard**

```
python app\dashboard.py
```

Open http://127.0.0.1:8050 and stop it with Ctrl+C. Options: `--port 8060`, `--root path\to\analytics-cup-football`.

Running cell by cell in VS Code or Jupyter (`jupyter lab`) works the same way, in this order. Add `--allow-errors` to
the nbconvert commands to keep going past a failing cell.

---

## The two notebooks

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

---

## The dashboard

- **Two tabs.** *Team plays* groups every movement by one team in the same moment of play (until the first pass);
  *Individual movements* lists runs and carries one by one. Pick a match (the two pose games are listed first), filter,
  and click any row.
- **Playback** runs in the browser: play, pause, step, scrub, speed, and jump to start / peak / prime / pass.
- **Usable space.** The main space layer shows space the movement opened *that a teammate can get to first*: strong
  teal lines, with the green star marking the best spot for the teammate who gains most. Faint teal lines show space
  that opened but nobody can reach in time (often decoy space). It comes from the same
  calculation that picks the green star (`find_beneficiary` returns the per-spot surface as `usable`).
- **Contours, not heat maps.** Every space layer is drawn as contour lines: usable space for teammates, prime
  space, designed space, a clicked attacker's "where I get first" area, and who controls the pitch (red lines where
  the attack controls it, blue where the defence does). A pulled defender is shown by a circle where he would have been without the movement (his
  expected spot), joined to where he is by a faint line. A legend under the pitch explains whatever is switched on. *Contour line strength* in the Layers panel thins or
  strengthens all of them; *Shade the space inside the contours* (on by default) tints the space so it stands out from
  the pitch, deeper where the lines are dense. Pitch control stays as lines only.
- **Layers:** who controls the pitch, space opened for teammates, where teammates should go (best suggestion; toggle to
  show all), where pulled defenders would have been (circles at their expected spots), lines from movers to the defenders they pull,
  prime space, designed space, vacated-spot cover, every defender's expected spot. Separate toggles for attacking
  players, defending players, ball and movement paths.
- **Click a player:** attackers show where they can get before the quickest defender; defenders show how far they are
  from where they would have been. Click again to clear.
- The table under the pitch shows who should go where at the current frame.
- **Opening a play** starts at the beginning of its window (before the movement), and the list opens filtered to
  movements matched to a SkillCorner run; clear the Verify box to see everything.
- **Verify against known examples.** The dropdown under the filters lists only movements with an outside check:
  matched to a SkillCorner run, not a SkillCorner run (biggest space first), SkillCorner "dangerous", SkillCorner pushed/broke the line, next pass reached (or
  missed) the predicted runner, predicted runner was a SkillCorner passing option, in the blind review, or the blind
  review disagreed with the model. While verifying, the other filters are ignored. The *Check* column tags each row
  (SK, ★ dangerous, L line, ✓/✗ next pass, R reviewed), *This play* lists the checks, and two *Verify* layers draw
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
| Dashboard shows old behaviour | `python scripts\extract_core.py`, restart, hard-refresh the browser (Ctrl+F5) |
| A notebook can't find the data | Run it from `notebooks/` (nbconvert does this automatically) |
| Tracking files ~130 bytes | Git LFS pointers: `git lfs pull` in `data/opendata` |

---

## Data and references

- SkillCorner open data, A-League 2024/25: tracking (broadcast, 10 fps), Dynamic Events, phases of play, body pose.
- Fernández & Bornn (2018), *Wide Open Spaces*: pitch control and space value.
- Mendes-Neves et al. (2025), *A Neighbor-based Approach to Pitch Ownership Models in Soccer*: uncertainty and model
  disagreement behind the defensive line.

Keep these out of git (`.gitignore`): `data/opendata/`, `data/cache/`, `data/outputs/`, `figures/review*/`.
