"""States: trend, 756-day stress percentile (T excluded), episodes (CLAUDE.md §2.5)."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.paths import REPO
from src.pit import Panel
from src.states import episode_ids, market_state_at, stress_percentile


def test_stress_percentile_excludes_T():
    # window before T = [10, 1, 1, 1, 1]; T value 5 -> 4 of 5 are <= 5 -> 80.
    # (a window that wrongly included T would be [1, 1, 1, 1, 5] -> 100)
    v = pd.Series([10.0, 1, 1, 1, 1, 5])
    assert stress_percentile(v, lookback=5) == pytest.approx(80.0)


def test_stress_percentile_needs_full_window():
    v = pd.Series([1.0, 2, 3])
    assert np.isnan(stress_percentile(v, lookback=5))


def test_market_state_at_matches_hand_computation():
    cfg = load_config(REPO / "config" / "fixture.yaml")
    rng = np.random.default_rng(7)
    n = 600
    dates = pd.bdate_range("2015-01-01", periods=n)
    close = 1000 * np.cumprod(1 + rng.normal(0.0003, 0.01, n))
    p = Panel(pd.DataFrame({"date": dates, "id": "^GSPC", "close": close}), holdout_start="2099-01-01")
    T = dates[-1]
    st = market_state_at(p.view(T), cfg)
    s = pd.Series(close, index=dates)
    sma = s.iloc[-200:].mean()
    assert st["sma200"] == pytest.approx(sma)
    assert st["trend"] == ("up" if close[-1] > sma else "down")
    lr = np.log(s).diff()
    vol = lr.rolling(21).std(ddof=1) * np.sqrt(252)
    assert st["vol21"] == pytest.approx(vol.iloc[-1])
    lb = cfg.market_state.stress_lookback
    window = vol.iloc[-1 - lb:-1]
    assert st["vol_pct"] == pytest.approx(100 * (window <= vol.iloc[-1]).mean())
    assert st["stress"] == (st["vol_pct"] >= 80)
    assert st["state"] == f"{st['trend']}_{'stress' if st['stress'] else 'calm'}"


def test_episode_ids_increment_on_state_change():
    s = pd.Series(["up_calm", "up_calm", "down_calm", "down_calm", "up_calm", "up_stress"])
    assert list(episode_ids(s)) == [1, 1, 2, 2, 3, 4]
