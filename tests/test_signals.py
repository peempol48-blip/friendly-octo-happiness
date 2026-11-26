"""MOM / LV formulas, eligibility counts, percentile ranks and quintiles (CLAUDE.md §2.3)."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.paths import REPO
from src.pit import Panel
from src.signals import compute_signals, quintiles, score_month


def _panel(prices: dict[str, np.ndarray], start="2015-01-01"):
    n = len(next(iter(prices.values())))
    dates = pd.bdate_range(start, periods=n)
    rows = []
    for sym, px in prices.items():
        rows.append(pd.DataFrame({"date": dates, "id": sym, "adj_close": px}))
    return Panel(pd.concat(rows), holdout_start="2099-01-01"), dates


@pytest.fixture
def cfg():
    return load_config(REPO / "config" / "fixture.yaml")


def test_mom_and_lv_match_hand_formula(cfg):
    rng = np.random.default_rng(1)
    px = 100 * np.cumprod(1 + rng.normal(0, 0.01, 300))
    p, dates = _panel({"A": px})
    T = dates[-1]
    s = compute_signals(p.view(T), ["A"], cfg).loc["A"]
    assert s["mom"] == pytest.approx(px[-1 - 21] / px[-1 - 252] - 1)
    r = px[1:] / px[:-1] - 1
    assert s["lv"] == pytest.approx(-np.std(r[-63:], ddof=1))
    assert bool(s["mom_eligible"]) and bool(s["lv_eligible"]) and bool(s["priced"])


def test_min_obs_rules(cfg):
    rng = np.random.default_rng(2)
    px = 100 * np.cumprod(1 + rng.normal(0, 0.01, 300))
    few = px.copy()
    few[-200:-160] = np.nan            # 41 missing prices -> >33 missing returns in the 252 window
    lvgap = px.copy()
    lvgap[-20:-10] = np.nan            # ~11 missing returns in the 63-day window -> < 55 valid
    p, dates = _panel({"A": px, "FEW": few, "LVG": lvgap})
    s = compute_signals(p.view(dates[-1]), ["A", "FEW", "LVG"], cfg)
    assert not s.loc["FEW", "mom_eligible"] and s.loc["FEW", "lv_eligible"]
    assert s.loc["LVG", "mom_eligible"] and not s.loc["LVG", "lv_eligible"]
    assert s.loc["FEW", "mom_n"] < 220 and s.loc["LVG", "lv_n"] < 55


def test_quintiles_ordinal_ties_by_id():
    s = pd.Series([1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                  index=["B", "A", "C", "D", "E", "F", "G", "H", "I", "J"])
    q = quintiles(s)
    # ties broken by id ascending: A is rank 1, B rank 2 -> both Q1 (N=10: 2 per quintile)
    assert q["A"] == 1 and q["B"] == 1 and q["C"] == 2 and q["J"] == 5
    assert sorted(q.value_counts().tolist()) == [2, 2, 2, 2, 2]
    q7 = quintiles(pd.Series(np.arange(7.0), index=list("abcdefg")))
    assert list(q7.values) == [1, 1, 2, 3, 3, 4, 5]  # floor((r-1)*5/7)+1


def test_score_month_skips_factor_below_min_eligible(cfg):
    rng = np.random.default_rng(3)
    prices = {f"S{i:02d}": 100 * np.cumprod(1 + rng.normal(0, 0.01, 300)) for i in range(25)}
    p, dates = _panel(prices)
    ids = list(prices)
    sc, skipped = score_month(p.view(dates[-1]), ids, cfg)
    assert skipped == {"mom": False, "lv": False}
    assert sc["mom_pct"].between(0, 100).all()
    assert set(sc.loc[sc["mom_eligible"], "mom_q"].unique()) == {1, 2, 3, 4, 5}
    # percentile rank uses average ties
    assert sc["mom_pct"].max() == pytest.approx(100.0)
    sc2, skipped2 = score_month(p.view(dates[-1]), ids[:19], cfg)  # 19 < min_eligible 20
    assert skipped2 == {"mom": True, "lv": True}
    assert sc2["mom_q"].isna().all()
