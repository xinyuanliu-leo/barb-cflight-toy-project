"""Sanity checks on the maths and on the shipped data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cflight_toy import methodology as M
from cflight_toy.truth import Truth

DATA = Path(__file__).resolve().parent.parent / "data"


def test_nbd_k_round_trip():
    for mean, k in [(0.3, 0.2), (0.8, 0.45), (2.5, 1.7)]:
        assert M.solve_nbd_k(mean, float(M.nbd_reach(mean, k))) == pytest.approx(k, rel=1e-6)


def test_nbd_frequency_matches_reach_and_mean():
    f = M.nbd_frequency(reach=0.75, mean=3.5, max_freq=60)
    assert f.sum() == pytest.approx(1)
    assert 1 - f[0] == pytest.approx(0.75)
    assert (f * np.arange(61)).sum() == pytest.approx(3.5, rel=1e-3)


def test_independence_formula():
    assert M.independent(np.array(0.5), np.array([0.2, 0.1, 0.0])) == pytest.approx(0.64)


def test_segments_cover_every_access_combination():
    assert len(set(M.SEGMENTS)) == M.N_SEG == 8
    assert M.SEGMENTS[0] == "No BVOD" and M.SEGMENTS[7] == "ITVX + C4 + Sky"
    assert M.SEG_HAS.sum() == 12


def test_zero_correlation_model_is_independence():
    model = M.DedupModel(np.zeros((len(M.AUDIENCES), len(M.PAIRS))), 0, 0, 0)
    rng = np.random.default_rng(0)
    lin = rng.uniform(0.2, 0.8, (M.N_SEG, len(M.AUDIENCES)))
    vod = rng.uniform(0, 0.3, (3, M.N_SEG, len(M.AUDIENCES)))
    assert np.allclose(model.predict(lin, vod), M.independent(lin, vod))


def test_positive_correlation_means_more_overlap_and_less_reach():
    rho = np.zeros((len(M.AUDIENCES), len(M.PAIRS)))
    rho[:, M.PAIRS.index((1, 2))] = 0.3  # ITVX x C4
    lin = np.full((M.N_SEG, len(M.AUDIENCES)), 0.5)
    vod = np.full((3, M.N_SEG, len(M.AUDIENCES)), 0.2)
    assert (M.DedupModel(rho, 0, 0, 0).predict(lin, vod) < M.independent(lin, vod)).all()


@pytest.fixture(scope="module")
def inputs():
    return M.load_inputs(DATA)


def test_cleaning_keeps_every_impression(inputs):
    cube = M.clean_impressions(inputs)
    by_service = inputs.impressions.groupby("service")["impressions"].sum()[M.SERVICES]
    assert np.allclose(cube.sum((1, 2, 3)), by_service.to_numpy())


def test_panel_weights_gross_up_to_universe(inputs):
    w = inputs.panel["weight"].to_numpy()
    for a, name in enumerate(M.AUDIENCES[:3]):  # the post-stratified audiences
        assert w[inputs.panel_aud[:, a]].sum() == pytest.approx(inputs.universes[name], rel=1e-3)


def test_segment_universes_add_up(inputs):
    u = M.segment_universes(inputs)
    assert np.allclose(u.sum(0), inputs.universes[M.AUDIENCES].to_numpy())


def test_account_frequency_file_matches_impressions(inputs):
    """Accounts x frequency cannot exceed impressions (10 means 10 or more)."""
    last = inputs.account_freq[inputs.account_freq["date"] == inputs.dates[-1]]
    floor = (last["frequency"] * last["accounts_cumulative"]).groupby(last["service"]).sum()
    total = inputs.impressions.groupby("service")["impressions"].sum()
    assert (floor <= total).all() and (floor > 0.95 * total).all()


def test_end_to_end_lands_near_truth(inputs):
    res = M.run(inputs, M.calibrate(inputs))
    truth = Truth(DATA)
    est = res.reach_total / truth.universe
    actual = truth.reach()["total"] / truth.universe
    assert np.abs(est - actual).max() < 0.03
    # Linear headline is the panel's own number: never moved by the modelling.
    assert (res.ladder.iloc[:, -1] >= res.linear_reach * truth.universe - 1e-6).all()
    # Naive addition must overstate.
    assert (res.ladder.iloc[:, 0] > truth.reach()["total"]).all()
