The README's figures go here:

- `space_map_players.png`: written automatically by `notebooks/04_where_space_opens.ipynb` (section 7b) when all
  matches are loaded (`python scripts/run_all.py` runs it). Quick mode leaves it alone. The players who draw the most
  space per 30 minutes with the ball; set `PLAYER_IDS` in that cell to draw chosen players instead.
- `validation.png`: written by `python scripts/readme_validation_figure.py` from the cached validation pass
  (`data/outputs/validation_pass_v_final.pkl`, saved by `notebooks/02_validation.ipynb` Section 2.2). (a) Defenders'
  distance from their expected spot in normal play against credited pulled defenders, with the team-block and
  role-average baselines' medians; (b) the final blind review's rates over its 264 random draws (docs/FINAL_REVIEW.md),
  with 95% Wilson intervals. Replaces `dashboard.gif` in the README.
- `validation_compare.png`: written by `python scripts/compare_detectors.py`. The final review's 264 random draws scored
  for three pull detectors: this model, the same pipeline with the role-average expected spot, and a simple rule
  (a defender who followed the runner). Rates are weighted to the review pool, with 95% bootstrap intervals; the rows
  only this model can answer (attacker, missed defenders, space, suggested teammate) are shown for it alone.
- `dashboard.gif`: a 6-second screen recording of the dashboard playing back a movement (pitch-control contours, the
  pulled defender with a line to where he would have been, the usable-space contours and the star with its arrow to
  the best-placed teammate). Recorded by hand, not generated; resized to 1400 px wide (about 5.5 MB). No longer in the
  README (replaced by `validation.png`), kept for reference.
- `space_map.png`: the same map by team, from section 7 (not in the README, kept for reference).
- `dashboard.png`: a screenshot of the whole dashboard used in the project (not in the README, kept for reference).
