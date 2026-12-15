The full run's results for the two quick matches (1925299 and 1996435), so `python scripts/run_all.py --quick` opens
the dashboard straight away, with the same results as the full run. Written by `scripts/export_quick_bundle.py` at the
end of every full `python scripts/run_all.py`; checked with `python scripts/check_quick_bundle.py`.

Scores and fitted models only, no SkillCorner tracking (that comes from `python scripts/get_data.py --quick`):
movements (`runs.pkl`), passes, usable space, the validation checks, the value surface and the expected-position
model (cut down to what these two matches need), and the showcase plays worked out ahead (`showcase_plays.json.gz`,
by `scripts/export_showcase.py`: rerun it after editing `app/showcase.csv`). `manifest.json` lists the versions they were made with; they load
with the versions pinned in `requirements.txt`.
