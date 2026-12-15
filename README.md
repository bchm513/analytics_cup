# Pulled Out of Position: how off-ball movement creates space

**Analytics Cup 2.0**

When a defender leaves the spot he would otherwise hold, space opens in the area he left behind. Much of the time, this is a reaction to an offensive player's movement. This project measures the movement of attacking players, gauges how those motions pull defenders from where they would have been, how valuable the space is that opens, and which teammates could take advantage of it. An interactive dashboard captures these motions frame by frame.

## Why

In 2018, Fernández & Bornn defined space generation, opening space for teammates by drawing defenders out of position, but measured it without asking where those defenders would otherwise have been. This project adds that counterfactual: it estimates where each defender would have been, calculates the difference in expected vs actual position, and weights the difference by danger using a value surface fitted to SkillCorner's xThreat. Models of where players should be have mostly graded defenders; here they credit the attacker who pulled one away and point to the teammate who can use the space, a contribution event data and run labels never see. This gives coaching staffs and scouts a view of how players move without the ball: who pulls defenders out of position, where they open space, and what tendencies can be taken advantage of.

<img src="docs/img/space_map_players.png" alt="Where A-League players pull defenses open" width="700">

## From Expected Position to Usable Space

1. **Where defenders would have been.** To begin, a kernel regression learns the usual position of every defender relative to
his team's block, weighted by how close the ball was to where it is now, for each role and phase of play. These positions are learned with a leave-one-out approach, meaning each match is scored by a model trained on the other 19.
2. **Which movements pull them.** A movement counts only if it stands out from its own team's shift. A defender is considered pulled only if he moves further and further from where he would have been while nobody covers his *spot*, the expected position he has left. To be clear, compared to a *run*, which is a SkillCorner label for a specific kind of off-ball action, this project detects *movements*, any player motion that stands out from his team's shift. A movement matches a run when both belong to the same player and their frame windows overlap by at least 30% of their combined length.
3. **How much space it opens.** A pitch control model, based on Fernández & Bornn's *Wide Open Spaces* work, is run twice. The first run captures defenders where they are and the second captures them where they would have been. The difference between the two pitch control results is the space created, weighted by a value surface fitted to SkillCorner's xThreat, so space near goal counts for far more than space in midfield. On the dashboard it is drawn as contour lines, with rings that mass together where more space has opened.
4. **Who can use it.** For each attacking teammate, every location on the pitch is scored by the space opened there, its xThreat, how open it is, and the offensive player's chance of getting there first. Together these form the usable space contour, where a star marks the best location for the teammate who gains the most, shown in the attacking team's color when a pass there is open and fading to gray as it becomes contested. How open a pass is comes from a pass-success model trained on SkillCorner's completion estimates for every passing option, using only what the tracking shows (pass length, defenders near the pass's path and the spot, the passer's and receiver's turns), then calibrated to real outcomes. The star sits where space and an easy pass meet, and when the runner has a clear run of at least 10 m toward goal, it moves ahead of him so he can run onto the ball.

<img src="docs/img/dashboard.gif" alt="The dashboard playing back a movement: a pulled defender, the space it opens and the best-placed teammate" width="600">

## Results

- **Few false alarms.** Players standing still are credited with space 2% of the time; random moments are credited with a pull 6% of the time, against 22% for real standout movements.
- **Better expected positions.** Defenders sit a median 6.6 m from their expected spot, closer than simpler models.
- **Agrees with SkillCorner.** SkillCorner's off-ball runs create space 1.8× as often as ordinary movement, and the pass model nearly matches SkillCorner's own estimate on unseen matches (AUC 0.87 against 0.90).
- **By eye.** In 310 graded movements, credited pulls were real 79% of the time and by the right attacker 80%; the suggested teammate was sensible 99% of the time.

All results are based off a blind review of 10% of the the total sample. See [docs/FINAL_REVIEW.md](docs/FINAL_REVIEW.md).
For full results, including what the model finds about teams and movement types see here: [docs/RESULTS.md](docs/RESULTS.md). 

## Open-source potential

The method needs only tracking data and a pitch-control model, so it carries over to other leagues and to basketball
spacing. The code is a small package (`src/spacecreation`) with the dashboard on top; turning the expected-position
model and the space-created measure into a reusable Python module is the natural next step.

## Run it yourself

Python 3.11–3.13 and git with [Git LFS](https://git-lfs.com), in a fresh virtual environment:

```
git clone <this repository> analytics-cup-football
cd analytics-cup-football
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Quick view** (about 5 minutes, mostly the install): downloads two matches and opens the dashboard on a set of showcase plays, using the full run's saved results, so nothing is computed:

```
python scripts/get_data.py --quick
python scripts/run_all.py --quick
```

**Full project** (all 20 matches; the first run takes several hours, then everything is cached):

```
python scripts/get_data.py --pose
python scripts/run_all.py
```

The code is also an installable package with a small API (`pip install -e .`, see `examples/quickstart.py`).
`docs/DEVELOPER_GUIDE.md` covers every section, setting and option.

## Data and license

Only the SkillCorner dataset provided for the Analytics Cup is used (tracking, Dynamic Events, phases of play, body
pose); it is downloaded by the script and not included here. Code under the MIT license (`LICENSE.md`).

References: Fernández & Bornn (2018), *Wide Open Spaces*; Mendes-Neves et al. (2025), *A Neighbor-based Approach to
Pitch Ownership Models in Soccer*.