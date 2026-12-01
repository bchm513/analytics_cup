"""Quick checks of the model's building blocks (no data needed), plus a smoke test that runs if data is present.

    pip install -e .[dev]
    pytest
"""
from pathlib import Path

import numpy as np
import pytest

from spacecreation import core

ROOT = Path(__file__).resolve().parents[1]


def test_grid_cell_round_trip():
    g = core.Grid(105.0, 68.0)
    k = np.arange(0, len(g.points), 97)
    assert np.array_equal(g.cell(g.points[k]), k)
    assert g.nx * g.ny == len(g.points)


def test_arrival_time_grows_with_distance():
    pts = np.array([[1.0, 0.0], [10.0, 0.0], [30.0, 0.0]])
    t = core.arrival_times(np.zeros((1, 2)), np.zeros((1, 2)), pts)[0]
    assert t[0] < t[1] < t[2]
    assert t[0] >= core.REACTION_S


def test_pitch_control_favours_the_closer_team():
    pts = np.array([[-10.0, 0.0], [10.0, 0.0]])
    att, dfn = np.array([[-10.0, 0.0]]), np.array([[10.0, 0.0]])
    zero = np.zeros((1, 2))
    pc = core.pitch_control(att, zero, dfn, zero, np.array([0.0, 0.0]), pts)
    assert pc[0] > 0.5 > pc[1]
    assert np.all((pc >= 0) & (pc <= 1))


@pytest.mark.skipif(not (ROOT / "data" / "outputs" / "runs_enriched.pkl").exists()
                    and not (ROOT / "data" / "quick" / "outputs" / "runs_enriched.pkl").exists(),
                    reason="no saved results (run scripts/run_all.py first)")
def test_api_smoke():
    from spacecreation import api
    quick = not (ROOT / "data" / "outputs" / "runs_enriched.pkl").exists()
    api.load(ROOT, quick=quick, verbose=False)
    R = api.movements()
    assert len(R) > 0 and {"created", "n_dragged"} <= set(R.columns)
    r = R.iloc[0]
    res = api.score_movement(r.match_id, r.player_id, r.frame_start, r.frame_end)
    assert np.isfinite(res["created"])
