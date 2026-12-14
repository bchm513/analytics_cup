# Final review (v_final, December 2026)

310 movements, each graded by eye in the dashboard with the model on screen. A movement the model credits shows every
defender it is credited with pulling, the space those pulls opened and the suggested teammate; a movement it doesn't
credit shows none of that. Each question checks for a false positive or a false negative, and every case was answered
yes or no (no "unsure").

**The sample.** Drawn from the 3,089 movements the review can draw (off-ball runs and carries that stand out from
their team's shift, outside set pieces and unsettled possession, with at least 0.3 s before the team's next pass):
140 random movements the model credits, 124 random movements it doesn't, 31 "top" movements picked for the space they
open, and 15 with patchy tracking. **The rates below use the 264 random draws**, which describe the whole pool; the
"top" cases are picked, not random. Intervals are 95% (Wilson).

## Results

| When the model credits a pull (140 random cases) | Right | Rate | 95% interval |
|---|---|---|---|
| The movement is a real run or carry | 117 of 140 | 83.6% | 76.6–88.8% |
| Every marked defender was really pulled out of position | 110 of 140 | 78.6% | 71.1–84.6% |
| It was this movement that pulled each of them | 112 of 140 | 80.0% | 72.6–85.8% |
| Both of the last two (the credit is fully right) | 94 of 140 | 67.1% | 59.0–74.4% |
| No other defender it pulled was missed | 134 of 140 | 95.7% | 91.0–98.0% |
| The space drawn (the contours) is where the pulls opened space | 129 of 140 | 92.1% | 86.5–95.6% |
| The suggested teammate is a sensible runner into it | 138 of 140 | 98.6% | 94.9–99.6% |
| The open / contested call on the suggestion is right | 138 of 140 | 98.6% | 94.9–99.6% |

| When the model credits nothing (124 random cases) | Right | Rate | 95% interval |
|---|---|---|---|
| The movement pulled nobody out of position (no false negative) | 113 of 124 | 91.1% | 84.8–95.0% |
| The movement is a real run or carry | 97 of 124 | 78.2% | 70.2–84.6% |

Across all 310 cases the figures are within a point or two of these (for example: really pulled 79.7%, right
attacker 79.1%, contours 93.0%, no missed pull 92.0%). The data was sound in 90.3% of cases (30 had a tracking or
possession-tagging problem).

**By kind.** Carries are credited more reliably than off-ball runs: defender really pulled 60 of 66 carries (91%)
against 77 of 106 off-ball runs (73%), right attacker 58 of 66 (88%) against 78 of 106 (74%).

## What goes wrong

From the notes (a case can appear under more than one heading):

| Theme | Cases | What it means |
|---|---|---|
| Another player pulled him | 20 (e.g. R16, R62, R105, R154, R228, R300) | The pull is real but another attacker caused it. The credit is decided over the whole movement and can't tell which of several attackers moving together pulled him. Three rules tested during development removed more right credits than wrong ones. |
| Minimal pull, or the defender is doing his job | 17 (e.g. R15, R150, R206, R211, R227, R271) | The defender ends up away from the model's expected spot but, judged by eye, in a sensible place (often following his man goal-side). Points at the expected spot, not at a minimum pull distance (a minimum removed real pulls first). The contours on these cases are the ones most often marked wrong. |
| Another defender also pulled | 14 (e.g. R22, R53, R62, R171, R259) | A second defender, or the only one, isn't credited. Behind most of the 11 false negatives. |
| Tracking back, moving with the play, clearances | 15 (e.g. R132, R156, R198, R266, R307) | Not an attacking run, though it stands out from the team's shift. |
| Kickoffs | 4 (R103, R140, R202, R238) | Kickoffs aren't treated as set pieces, so the restart's runs are scored as open play. |
| Possession tagging | 15 (e.g. R37, R121, R200, R201, R286) | SkillCorner's possession windows run past a clearance, a loss of the ball or the ball going out. |
| Tracking | 12 (e.g. R08, R146, R205, R299) | Jitter, jumping positions, ghost or missing players. |

## Good examples

Marked "great", "good" or "solid example" by the reviewer: R18, R20, R26, R28, R56, R102, R115, R120, R122, R123,
R133, R143, R153, R167, R207, R218, R222, R224, R229, R243, R249, R257, R258, R260, R265, R289, R301, R306, R309.

## How this compares with development

The development sets (15–18, the same checklist) gave 90% for "really pulled" and 91% for "right attacker". The final
figures are about 10 points lower, mostly because every case had to be answered yes or no: in development, borderline
cases were often marked unsure and left out. The final numbers are the honest ones.
