<!-- DRAFT. The rules require this README in your own words: rewrite it before submitting, keep it under 1,000 words
and at most two figures or tables, and match it to your video. Fill every [number] from data/outputs/run_comparison/
report.md and the validation scorecard after the full 20-match run. Delete this comment. -->

# Pulled Out of Position: how off-ball movement creates space

**Analytics Cup 2.0 · Football · Defensive positioning** · SkillCorner A-League 2024/25 tracking, Dynamic Events and
body pose

When a defender leaves the spot he would otherwise hold, space opens behind him. Most of the time, the reason is a
teammate of the ball carrier who never touches the ball. This project measures that: for every off-ball movement, how
far it pulls defenders from where they would have been, how much valuable space that opens, and which teammate could
use it. An interactive dashboard shows it frame by frame.

## Why

Event data only sees the ball, and run labels only describe the runner. Coaches talk about players who "drag" a
defender to free a teammate, but that effect is invisible in both. Defensive positioning is the other side of the same
question: if we know where a defender would have been, we can see when and why he isn't there, without calling it a
mistake.

## How it works

1. **Where defenders would have been.** For each defender, a model learns his usual position relative to his team's
   block, given where the ball is and the phase of play, from the other matches (never the one being scored).
2. **Which movements pull them.** A movement counts only if it stands out from its own team's shift, and a defender
   is credited as pulled only if he moves away from where he would have been, further over time, while nobody covers
   his spot. Keepers are never part of it, and there is no space behind the keeper.
3. **How much space it opens.** Pitch control (Fernández & Bornn) with defenders where they are, against defenders
   where they would have been, weighted by a value surface fitted to SkillCorner's xThreat.
4. **Who can use it.** For each teammate: space × value × how open it is × whether he gets there first. The result is
   the "usable space" contour and the green star for the best-placed teammate.

## Does it hold up?

- **Noise and ordinary movement.** The same model scores random windows: players standing still (noise, [x]%) and
  random off-ball movement ([y]%).
- **SkillCorner's runs.** Every SkillCorner off-ball run is scored with the same model on SkillCorner's own frames.
  They create space [a]% of the time, [k]× ordinary movement.
- **The next pass.** When a pass follows a movement, it goes to the predicted teammate [b]% of the time, against [c]%
  for a random eligible teammate.
- **By eye.** A blind review of [n] cases: movement real [r1]%, pulled defenders correct [r2]%.

![Space created by SkillCorner runs and other off-ball movement](docs/img/space_by_group.png)

## What it finds

- Our detector overlaps [98]% of SkillCorner's runs and finds about [7]× as many off-ball movements, mostly
  jogging-pace (median [3.0] m/s against [4.6] m/s).
- SkillCorner's runs are the high-yield movements: [12–16]% create space. Ordinary off-ball movement creates space
  [8–9]% of the time, about [4]× noise. Because there is so much of it, it produces [69]% of all space created.
- Untagged movements that create the most space are players stretching away from the ball and coming toward it:
  width and support that pull a defender without being a threat to receive. [Name one clear example.]
- Where it opens: [share]% of space opens through the center, [share]% in the half-spaces and [share]% wide. [Team]
  draws space wide at [k]× the league rate; [team] concedes the most in the box. [Players by zone.]
- Being pulled is not the same as defending badly: the defender is often doing his job by following a threat.

## The dashboard

![The dashboard: usable space contours, a pulled defender and the best-placed teammate](docs/img/dashboard.png)

Pick a match and a play (team plays or individual movements) and play it back. Contours show usable space (shaded,
deeper where the lines are dense), circles show where pulled defenders would have been with a faint line to where they
are, and the green star marks the best-placed teammate. A Verify filter lists plays with an outside check, such as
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
