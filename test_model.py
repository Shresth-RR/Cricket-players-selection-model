import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import superr_pressure_model as M
import synth


@pytest.fixture(scope="module")
def pipeline():
    balls, matches, comps = synth.make()
    d, m = M.prepare(balls, matches, comps)
    d = M.win_prob(d)
    d = M.tiers(d, m)
    d = M.add_flags(d)
    return d


def test_win_probability_is_a_probability(pipeline):
    assert pipeline.wp.between(0, 1).all() and pipeline.wp_n.between(0, 1).all()


def test_terminal_ball_uses_real_result(pipeline):
    """Regression: the last ball of a chase must be valued from the actual result (43 balls were once valued as losses)."""
    last = pipeline.groupby("match_id").tail(1)
    last = last[last.innings == 2]
    won = (last.batting_team_id == last.win_team_id)
    assert (last.wp_n[won] == 1).all() and (last.wp_n[~won] == 0).all()


def test_leverage_nonnegative_and_hp_share(pipeline):
    assert (pipeline.li >= 0).all()
    assert 0.2 < pipeline.hp.mean() < 0.32      # top quartile by construction, per innings and phase


def test_shrinkage_is_monotone():
    k = M.CFG["shrink"]["H"]
    n = np.array([10, 50, 200, 1000])
    s = n / (n + k)
    assert (np.diff(s) > 0).all() and s.max() < 1


def test_weights_sum_to_one():
    assert abs(sum(M.CFG["weights"].values()) - 1) < 1e-9
    assert abs(sum(M.CFG["final_blend"]) - 1) < 1e-9


def test_side_frame_has_one_row_per_faced_ball(pipeline):
    x = M.side_frame(pipeline, "bat")
    assert len(x) == pipeline.faced.sum()
    assert np.isfinite(x.v).all()


def test_exact_extras_override_estimates():
    balls, matches, comps = synth.make(10)
    balls["extras_type"] = "wide"
    balls["extras_runs"] = 5.0
    d, _ = M.prepare(balls, matches, comps)
    assert (d.extra == 5).all()
