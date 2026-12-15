Fitted models kept in the repository, so a quick run (`python scripts/run_all.py --quick`) uses the same models as
the full results without fitting anything. A full run (`python scripts/run_all.py`) refits both and copies them here.

- `pass_model.pkl`: the pass-success model and the played model (`scripts/fit_pass_model.py`), fitted on all 20
  matches.
- `room_threshold.json`: the "little free room" threshold and the keep-the-ball curve (`scripts/fit_room_threshold.py`).

These are fitted parameters, not SkillCorner data. Without them the dashboard falls back to a simple stand-in pass
model and the default threshold in `core.py`, and says so at the top.
