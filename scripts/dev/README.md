One-off checks and tools used while developing and tuning the model. None of them is needed to run the project; each
explains itself at the top of the file. Run them from the project folder, e.g. `python scripts/dev/count_examples.py`.

| Script | What it answers |
|---|---|
| `count_examples.py` | how many movements and team plays there are, and how big a review sample is |
| `compare_versions.py` | did a rescore change any movement, credit or space number? (two pipeline versions) |
| `feature_importance.py` | which inputs the two pass models lean on |
| `check_pass_lane.py` | does the pass model see defenders between passer and receiver? |
| `check_other_pulls.py` | would a pulled-by-another-teammate rule take the right credits away? |
| `check_short_small.py` | how much of the review pool is too short to judge or opens too little space? |
| `check_pull_and_run.py` | would a minimum pull, or a stricter run test, separate the review answers? |
| `count_keeper_kicks.py` | how many movements long keeper kicks from open play leave out |
| `show_aerial.py` | set-piece restarts where the ball flew over players |
| `update_scorecard_review.py` | Writes the final review's rates into a saved validation scorecard (replaces the old "pending" row) without rerunning notebook 02 |
| `tidy_in_place.py` | moves anything outside the clean project into `_archive/` (dry run first) |
