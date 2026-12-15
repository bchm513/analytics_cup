# Results

The full checks behind the README's summary, from the final run (`v_final`, all 20 matches). Equations are in
[METHODS.md](METHODS.md); the final by-eye review is written up in [FINAL_REVIEW.md](FINAL_REVIEW.md). The numbers
come from `data/outputs/validation_scorecard.csv`, `data/outputs/run_comparison/report.md` and
`data/outputs/zones/summary.md`.

## Does it hold up?

- **Noise.** The same model scores 2,000 random windows of players standing still: none is credited with space
  (0%, 95% interval 0–1%). Any random window is credited 3% of the time.
- **Not ordinary play.** Random moments are credited with a pull 2% of the time (1–4%, 300 moments), against 24% for
  real standout movements.
- **Expected positions.** In normal play, defenders sit a median 6.6 m from their expected spot (36% within 5 m),
  closer than a team-block model (7.1 m) or a role-only model (23.3 m).
- **SkillCorner's runs.** Every SkillCorner off-ball run is scored with the same model on SkillCorner's own frames.
  Like for like (leaving out movements that only follow the team's shift), they create space 18% of the time,
  2.5× ordinary off-ball movement (7%).
- **Agrees with SkillCorner's values.** SkillCorner passing options that fall in the space we draw are worth more
  xThreat than options elsewhere (0.019 against 0.012, 144 options, p = 1.5e-07), and the suggested teammate is one
  of SkillCorner's passing options 30% of the time, against 24% for a random eligible teammate.
- **Space leads somewhere.** Plays that create space reach the final third 7% more often and end in a shot 1% more
  often than plays from the same third that don't. Passes into created space break a line 7% more often than other
  passes of the same length into the same third, with the same completion rate.
- **Repeatable and robust.** Player space creation in odd and even matches agrees (Spearman 0.69, 8 players with
  enough minutes), and player rankings hold under six other threshold settings (Spearman 0.91–1.00).
- **Coordinates.** The defensive line height matches SkillCorner's within 0.3 m on average.
- **Pass success.** On 16,054 real passes, each from a match the model never saw, it separates completed from failed
  passes nearly as well as SkillCorner's own estimate (AUC 0.87 against 0.90; Brier 0.099 against 0.084),
  and its percentages match what happened. A pass under 70% counts as contested.
- **By eye.** 310 movements graded in the dashboard with the model on screen (264 drawn at random; details in
  [FINAL_REVIEW.md](FINAL_REVIEW.md)). When the model credits a pull, the defender was really pulled out of
  position 79% of the time and by the right attacker 80%; the space drawn was right 92%, the suggested teammate
  sensible 99% and the open/contested call right 99%. When it credits nothing, it missed a real pull 9% of the time.

## What it doesn't show

- **It doesn't predict the next pass.** The suggested teammate receives the next pass 11% of the time, about the same
  as a random teammate (12%) and below the nearest one (29%), and 1% of passes land in the space drawn. The model
  marks where space opened and who could use it, not where players chose to play the ball.
- **SkillCorner's line flags.** Runs SkillCorner flags as pushing the defensive line pull a back-line defender 40% of
  the time, against 34% for other runs: in the expected direction, but not a clear difference (p = 0.076).
- **SkillCorner's "dangerous" label.** Dangerous runs create space about as often as other matched runs (19% against
  20%), though slightly more of it (mean 0.011 against 0.008, p = 0.00026): space for teammates is a different thing
  from a run's threat to receive.

## What it finds

- **Coverage.** SkillCorner tags 9,898 off-ball runs: the detector catches 69% of them, overlaps 30% more in part,
  and misses 1%. It finds 72,683 off-ball movements in all, about 7× as many, 91% of them untagged and mostly at
  jogging pace (median 3.1 m/s against 4.7 m/s for SkillCorner's runs).
- **Who creates the space.** SkillCorner's runs are the high-yield movements (18% create space). Untagged movements
  create space less often (9% once those that only follow the team's shift are left out, close to ordinary movement),
  but there are so many that they produce 63% of all space created.
- **Untagged movements that create the most space** are players coming toward the ball (26% of all space), moving
  away from it and running to or beyond the last line (11% each): support and width that pull a defender without
  being a threat to receive. 40% of untagged movements only follow the team's shift and never create space.
- **Carries.** Carries produce a quarter of all space created (25%), more than any single kind of off-ball run.
- **Where it opens.** 63% through the center, 33% in the half-spaces and 4% wide; by depth, 63% in the final third,
  17% in the penalty box and 21% in the middle third of the defense's half.
- **Teams.** Sydney FC create space in the penalty box at 1.8× the league rate and Brisbane FC at 1.7×; Auckland FC
  open the left wing at twice the league rate. Perth Glory concede 2.3× the league rate in the penalty box, and
  Newcastle 2.6× on their left wing.
- **Players.** Per 30 minutes with the ball, F. Gallegos (Auckland FC) draws the most space in the final third or
  box (1.16), ahead of N. Atkinson (Melbourne City, 0.86) and L. Verstraete (Auckland FC, 0.84).
- Being pulled is not the same as defending badly: the defender is often doing his job by following a threat.
