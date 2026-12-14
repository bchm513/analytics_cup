# Pulled Out of Position: how off-ball movement creates space

**Analytics Cup 2.0**

When a defender leaves the spot he would otherwise hold, space opens in the area he left behind. Much of the time, this is a reaction to an offensive player's movement. This project measures the movement of attacking players, gauges how those motions pull defenders from where they would have been, how valuable the space is that opens, and which teammates could take advantage of it. An interactive dashboard captures these motions frame by frame.

## Why

In 2018, Fernández & Bornn defined space generation, opening space for teammates by drawing defenders out of position, but measured it without asking where those defenders would otherwise have been. This project adds that counterfactual: it estimates where each defender would have been, calculates the difference in expected vs actual position, and weights the difference by danger using a value surface fitted to SkillCorner's xThreat. Models of where players should be have mostly graded defenders; here they credit the attacker who pulled one away and point to the teammate who can use the space, a contribution event data and run labels never see.

## From Expected Position to Usable Space

1. **Where defenders would have been.** To begin, a kernel regression learns the usual position of every defender relative to
   his team's block, weighted by how close the ball was to where it is now, for each role and phase of play. These positions are learned with a leave-one-out approach, meaning each match is scored by a model trained on the other 19.
2. **Which movements pull them.** A movement counts only if it stands out from its own team's shift. A defender is considered pulled only if he moves further and further from where he would have been while nobody covers his *spot*, the expected position he has left. To be clear, compared to a *run*, which is a SkillCorner label for a specific kind of off-ball action, this project detects *movements*, any player motion that stands out from his team's shift. A movement matches a run when both belong to the same player and their frame windows overlap by at least 30% of their combined length.
3. **How much space it opens.** A pitch control model, based on Fernández & Bornn's *Wide Open Spaces* work, is run twice. The first run captures defenders where they are and the second captures them where they would have been. The difference between the two pitch control results is the space created, weighted by a value surface fitted to SkillCorner's xThreat, so space near goal counts for far more than space in midfield. On the dashboard it is drawn as contour lines, with rings that mass together where more space has opened.
4. **Who can use it.** For each attacking teammate, every location on the pitch is scored by the space opened there, its xThreat, how open it is, and the offensive player's chance of getting there first. Together these form the usable space contour, where a star marks the best location for the teammate who gains the most, shown in the attacking team's color when a pass there is open and fading to gray as it becomes contested. How open a pass is comes from a pass-success model trained on SkillCorner's completion estimates for every passing option, using only what the tracking shows (pass length, defenders near the pass's path and the spot, the passer's and receiver's turns), then calibrated to real outcomes. The star sits where space and an easy pass meet, and when the runner has a clear run of at least 10 m toward goal, it moves ahead of him so he can run onto the ball.

## Does it hold up?

- **Noise.** The same model scores random windows. Players standing still are credited with space 2% of the time,
  so false alarms are rare.
- **Expected positions.** Defenders sit a median 6.6 m from their expected spot, closer than a simple team-block
  model (7.2 m) or a role-only model (22.3 m).
- **Not ordinary play.** Random moments are credited with a pull 6% of the time, real standout movements 22%.
- **SkillCorner's runs.** Every SkillCorner off-ball run is scored with the same model on SkillCorner's own frames.
  Like for like, they create space 18% of the time, 1.8× ordinary off-ball movement (10%).
- **Space leads somewhere.** Plays that create space reach the final third 9% more often and end in a shot 2% more
  often than plays from the same third that don't.
- **Robust.** Player rankings hold under other thresholds (Spearman 0.70–1.00).
- **Pass success.** On 16,054 real passes, each from a match the model never saw, it separates completed from failed
  passes nearly as well as SkillCorner's own estimate (AUC 0.87 against 0.90), and its percentages match what
  happened. A pass under 70% counts as contested.
- **By eye.** 310 movements graded in the dashboard with the model on screen (264 drawn at random; details in
  [docs/FINAL_REVIEW.md](docs/FINAL_REVIEW.md)). When the model credits a pull, the defender was really pulled out of
  position 79% of the time and by the right attacker 80%; the space drawn was right 92%, the suggested teammate
  sensible 99% and the open/contested call right 99%. When it credits nothing, it missed a real pull 9% of the time.

![Space created by SkillCorner runs and other off-ball movement](docs/img/space_by_group.png)
**TEMPORARY NEED TO UPDATE**
 
## What it finds

- Our detector overlaps 99% of SkillCorner's runs and finds about 7× as many off-ball movements, mostly
  jogging-pace (median 3.1 m/s against 4.7 m/s).
- SkillCorner's runs are the high-yield movements: 18% create space. Ordinary off-ball movement creates space
  10–11% of the time, about 5× noise. Because there is so much of it, it produces 71% of all space created.
- Untagged movements that create the most space are players moving away from the ball (26% of all space) and coming
  toward it (22%): width and support that pull a defender without being a threat to receive. K. Bos (Melbourne
  Victory, P1 08:07) is a standout: 21 m toward the ball.
- Where it opens: 72% centered through the middle, 26% in the half-spaces, 2% wide. Sydney FC draw space wide at
  twice the league rate; Perth Glory concede 2.1× the league rate in the box.
- Being pulled is not the same as defending badly: the defender is often doing his job by following a threat.

## The dashboard

![The dashboard: usable space contours, a pulled defender and the best-placed teammate](docs/img/dashboard.png)
**TEMPORARY NEED TO UPDATE**

Pick a match and a play (team plays or individual movements) and play it back. Contours show usable space (shaded,
deeper where the lines are dense), circles show where pulled defenders would have been with a faint line to where they
are, and the team-colored star marks the best-placed teammate. A Verify filter lists plays with an outside check, such as
SkillCorner run labels, the next pass and the blind review, and a zone filter keeps plays whose space opens wide, in
the half-spaces, through the center or in the box. Each team keeps one color throughout: red for the home team, blue for the away team.

## Open-source potential

The method needs only tracking data and a pitch-control model, so it carries over to other leagues and to basketball
spacing. The code is a small package (`src/spacecreation`) with the dashboard on top; turning the expected-position
model and the space-created measure into a reusable Python module is the natural next step.

## Run it yourself

Python 3.10–3.12, in a fresh virtual environment:

```
git clone <this repository> analytics-cup-football
cd analytics-cup-football
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py --pose  # SkillCorner data (needs git with Git LFS)
```

Then either a quick look (the two pose matches, about 15 minutes, opens the dashboard):

```
python scripts/run_all.py --quick
```

or the full project (all 20 matches; the first run takes several hours, then everything is cached):

```
python scripts/run_all.py
```

The code is also an installable package with a small API (`pip install -e .`, see `examples/quickstart.py`).
`docs/DEVELOPER_GUIDE.md` covers every section, setting and option.

## Data and license

Only the SkillCorner dataset provided for the Analytics Cup is used (tracking, Dynamic Events, phases of play, body
pose); it is downloaded by the script and not included here. Code under the MIT license (`LICENSE.md`).

References: Fernández & Bornn (2018), *Wide Open Spaces*; Mendes-Neves et al. (2025), *A Neighbor-based Approach to
Pitch Ownership Models in Soccer*.