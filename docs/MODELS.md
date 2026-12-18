# Models used

A plain-language list of every model in the project: what kind of model it is, what it is fitted on (if anything),
and how it was checked. The equations, with every constant, are in [METHODS.md](METHODS.md); the code is in
`src/spacecreation/core.py` (generated from `notebooks/01_pipeline.ipynb`) unless a script is named.

| # | Model | Kind | Fitted on | Checked by |
|---|---|---|---|---|
| 1 | Movement detection | Rules (speed and duration thresholds) | Nothing | Matching to SkillCorner's runs |
| 2 | Pitch control | Physics-style influence model (Fernández & Bornn, 2018) | Nothing: fixed parameters | Not checked on its own |
| 3 | Value surface | Kernel-smoothed xThreat map | SkillCorner's xThreat at passing options | Not checked on its own |
| 4 | Expected spot | Nadaraya–Watson kernel regression | Defender positions in the other 19 matches | Leave-one-match-out error against two baselines |
| 5 | Pull test | Rules on movement, direction and distance | Nothing: thresholds set during development | Blind review |
| 6 | Space created | Counterfactual difference of two pitch-control maps | Nothing | Noise checks, blind review, detector comparison |
| 7 | Arrival time | Kinematic (reaction time, then top speed) | Nothing: fixed parameters | Not checked on its own |
| 8 | Keep-the-ball curve | Isotonic regression | 300 real passes into opened space | Monotone by construction |
| 9 | Pass success | Gradient-boosted trees, then calibration | About 48,000 SkillCorner passing options; real completions | Held out by match: AUC 0.867; calibration within 1 point |
| 10 | Pass attempted | Gradient-boosted trees (classifier), then calibration | Which SkillCorner option was played | Held out by match: AUC 0.634 |

## 1. Movement detection

**Off-ball runs:** a player on the team in possession, away from the ball, moving at 2.24 m/s (5 mph) or faster for
at least 0.7 s. **Carries:** SkillCorner's possessions flagged as carries that cover real ground. A movement then has
to stand out from its team's shift (at least 3 m beyond it, 2 m of that ahead) to be scored at all. A detected run
matches a SkillCorner run when the same player's frame windows overlap by at least 30% (intersection over union).

## 2. Pitch control

Each player has a zone of influence shaped like a bivariate normal distribution: centered half a second ahead of
him, stretched along his direction of travel as he speeds up, and wider the farther he is from the ball. The attack
controls a point when its players' combined influence outweighs the defenders' (a logistic function of the
difference). Nothing is fitted; the parameters follow *Wide Open Spaces*.

## 3. Value surface

SkillCorner's xThreat at every passing option in the 20 matches, smoothed with a 4 m Gaussian kernel on a 1 m grid
and mirrored left to right. It answers: how dangerous is it to have the ball here?

## 4. Expected spot (where a defender would have been)

A **Nadaraya–Watson kernel regression**: a weighted average of where defenders in the same role stood, relative to
their team's center, in similar moments. "Similar" means the ball was in a similar place (Gaussian weights, 7 m
bandwidth), in the same phase of play and possession state. It falls back to all teams or all phases when data is
thin. It is **leave-one-match-out**: a match is always scored by a model fitted on the other 19. Two corrections
follow: the defender's offset at the start of the movement is carried forward (so being out of position already
isn't credited), and the spot is kept on the pitch.

*Checked:* median distance from the expected spot in normal play is 6.6 m, against 7.1 m for a team-block baseline
(team center plus the role's average offset) and 23.3 m for a role-average spot (`scripts/readme_validation_figure.py`).

## 5. Pull test

Rules, not a fitted model: the runner is the defender's nearest attacker for at least 40% of the movement, the
defender moves differently from his own line and roughly in the runner's direction, ends at least 1.5 m from his
expected spot and further from it than at the start, and stays within 20 m of the runner. Carries use a
step-to-the-ball version. The thresholds were set during development review rounds, then frozen.

## 6. Space created

The **counterfactual**: pitch control computed twice, once as it happened and once with each pulled defender put back
at his expected spot. The difference, weighted by the value surface and by how reachable each point is, summed over
the pitch, is the space created, in **xT·m²** (xThreat-weighted square meters, an arbitrary unit).

## 7. Arrival time and free room

A player keeps running for 0.7 s (reaction time), then heads straight for the point at 7 m/s. Comparing a teammate's
arrival time with the quickest defender's, through a logistic curve, gives his chance of getting there first; summed
over the opened space near a spot, that is his **free room** in m².

## 8. Keep-the-ball curve

**Isotonic regression** (an increasing step fit, then smoothed) of whether the team still had the ball 2 s after a
pass, against the free room at the target, fitted on 300 real passes into opened space (`scripts/fit_room_threshold.py`).

## 9. Pass success

**Gradient-boosted regression trees** (scikit-learn `HistGradientBoostingRegressor`, with monotone constraints so a
longer pass or a closer defender can never make a pass easier) fitted to SkillCorner's completion estimate for about
48,000 passing options. Inputs come from tracking only: pass length, how soon a defender reaches the ball's path and
the spot, defenders near the path, spot and ball, the passer's turn, pressure on the passer, forward and sideways
distance, width and xThreat gain. The output is then **calibrated** to real completions with a logistic fit on the
log-odds (Platt scaling) (`scripts/fit_pass_model.py`).

*Checked:* held out by match, it ranks real passes with AUC 0.867 (SkillCorner's own estimate: 0.896), and on 16,054
passes from unseen matches its predictions are off by under 1 percentage point on average.

## 10. Pass attempted

**Gradient-boosted classification trees** with the same inputs plus how the option compares with the passer's best
other option, fitted to which option was actually played and calibrated the same way. AUC 0.634: weaker, used only
to flag rarely tried passes as contested.

## Statistics used to check the models

- **Wilson score intervals** for the blind-review rates (`docs/FINAL_REVIEW.md`).
- **Bootstrap** (resampling cases within credited and uncredited groups) for the detector comparison, with each case
  weighted by how often its group occurs (`scripts/compare_detectors.py`).
- **Leave-one-match-out** fitting for the expected spot, and evaluation held out by match for the pass models,
  so no match grades itself.

## Data not used by any model

Body-pose data is downloaded for the two pose matches (listed first in the dashboard) but no model uses it yet;
facing direction as a pass-model input is an open item.
