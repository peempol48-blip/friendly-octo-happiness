"""S6 weights: market_only map, RS63 sign map, both = mean, static_matched = average, skips."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.paths import REPO
from src.weights import METHODS, combine_stock_weights, method_weights


@pytest.fixture
def cfg():
    return load_config(REPO / "config" / "fixture.yaml")


def _inputs():
    dates = pd.to_datetime(["2016-01-29", "2016-02-29", "2016-03-31", "2016-04-29", "2016-05-31"])
    states = pd.Series(["up_calm", "up_stress", "down_calm", "down_stress", "undefined"], index=dates)
    rs63 = pd.Series([0.02, -0.01, 0.0, np.nan, 0.05], index=dates)
    skipped = pd.DataFrame({"mom": False, "lv": False}, index=dates)
    return dates, states, rs63, skipped


def test_market_and_factor_maps_and_both(cfg):
    dates, states, rs63, skipped = _inputs()
    w = method_weights(states, rs63, skipped, cfg)
    assert list(w["static"]) == [0.5] * 5
    assert list(w["market_only"]) == [0.50, 0.50, 0.40, 0.25, 0.50]
    assert list(w["factor_only"]) == [0.65, 0.35, 0.50, 0.50, 0.65]
    np.testing.assert_allclose(w["both"], (w["market_only"] + w["factor_only"]) / 2)


def test_static_matched_equals_time_average(cfg):
    dates, states, rs63, skipped = _inputs()
    w = method_weights(states, rs63, skipped, cfg)
    for m in ("market_only", "factor_only", "both"):
        assert np.allclose(w[f"static_matched_{m}"], w[m].mean())
    assert set(METHODS) == set(w.columns)


def test_skipped_factor_moves_weight_to_the_other_sleeve(cfg):
    dates, states, rs63, skipped = _inputs()
    skipped.loc[dates[0], "mom"] = True
    skipped.loc[dates[1], "lv"] = True
    w = method_weights(states, rs63, skipped, cfg)
    assert (w.loc[dates[0]] == 0.0).all()
    assert (w.loc[dates[1]] == 1.0).all()


def test_combined_stock_weights_add_overlaps_and_sum_to_one():
    mom = pd.Series(1 / 3, index=["A", "B", "C"])
    lv = pd.Series(0.5, index=["C", "D"])
    w = combine_stock_weights(0.65, mom, lv)
    assert w["C"] == pytest.approx(0.65 / 3 + 0.35 / 2)
    assert w.sum() == pytest.approx(1.0)
    assert combine_stock_weights(0.0, pd.Series(dtype=float), lv).sum() == pytest.approx(1.0)
