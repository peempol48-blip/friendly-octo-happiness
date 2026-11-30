"""E5 evaluator: hand-checked operator values, NaN instead of inf, short history, causality check."""

import numpy as np
import pandas as pd
import pytest

import src.mining.evaluate as ev
from src.mining.dsl import parse
from src.mining.evaluate import causality_ok, factor_at
from src.pit import Panel

IDS = ["A", "B", "C"]


@pytest.fixture
def tiny():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=40)
    rows = []
    for k, i in enumerate(IDS):
        px = 50 * (k + 1) * np.cumprod(1 + rng.normal(0, 0.02, len(dates)))
        vol = rng.uniform(1e5, 1e6, len(dates))
        rows.append(pd.DataFrame({"date": dates, "id": i, "adj_close": px, "adj_open": px * 0.99,
                                  "adj_high": px * 1.01, "adj_low": px * 0.98, "volume": vol}))
    return Panel(pd.concat(rows), holdout_start="2099-01-01"), dates


def _wide(panel, field):
    return panel.wide(field)[IDS]


def test_operators_match_hand_computation(tiny):
    p, dates = tiny
    T = dates[-1]
    v = p.view(T)
    px, vol = _wide(p, "adj_close"), _wide(p, "volume")
    np.testing.assert_allclose(factor_at(v, IDS, parse("delay(adj_close, 1)")), px.iloc[-2].values)
    np.testing.assert_allclose(factor_at(v, IDS, parse("ts_mean(adj_close, 5)")), px.iloc[-5:].mean().values)
    last5 = px.iloc[-5:]
    exp_rank = [(last5[c] <= last5[c].iloc[-1]).mean() for c in IDS]
    np.testing.assert_allclose(factor_at(v, IDS, parse("ts_rank(adj_close, 5)")), exp_rank)
    np.testing.assert_allclose(factor_at(v, IDS, parse("rank(adj_close)")), px.iloc[-1].rank(pct=True).values)
    ret = px.pct_change()
    exp_corr = [np.corrcoef(ret[c].iloc[-10:], vol[c].iloc[-10:])[0, 1] for c in IDS]
    np.testing.assert_allclose(factor_at(v, IDS, parse("ts_corr(ret, volume, 10)")), exp_corr)
    np.testing.assert_allclose(factor_at(v, IDS, parse("-ts_sum(ret, 21)")), -ret.iloc[-21:].sum().values)


def test_division_by_zero_gives_nan_not_inf(tiny):
    p, dates = tiny
    out = factor_at(p.view(dates[-1]), IDS, parse("ret / (adj_close - adj_close)"))
    assert out.isna().all() and not np.isinf(out.fillna(0)).any()


def test_window_longer_than_history_gives_nan(tiny):
    p, dates = tiny
    out = factor_at(p.view(dates[9]), IDS, parse("ts_mean(adj_close, 20)"))
    assert out.isna().all()
    ok = factor_at(p.view(dates[-1]), IDS, parse("ts_mean(adj_close, 20)"))
    assert ok.notna().all()


def test_members_missing_from_the_panel_are_nan(tiny):
    p, dates = tiny
    out = factor_at(p.view(dates[-1]), IDS + ["ZZZ"], parse("ts_mean(adj_close, 5)"))
    assert list(out.index) == IDS + ["ZZZ"] and np.isnan(out["ZZZ"]) and out[IDS].notna().all()


def test_causality_check_passes_and_catches_a_leak(tiny, monkeypatch):
    p, dates = tiny
    ts = list(dates[25:35])
    ids_by_t = {t: IDS for t in ts}
    node = parse("ts_mean(ret, 5) - rank(volume)")
    assert causality_ok(p, node, ids_by_t, ts, n=3, seed=1) is True

    def leaky_tail(view, field, n, ids):
        w = view.panel.wide(field)
        pos = int(w.index.searchsorted(view.as_of, side="right"))
        return w.iloc[max(0, pos - n + 1):pos + 1].reindex(columns=list(ids))  # one row past T

    monkeypatch.setattr(ev, "_tail", leaky_tail)
    assert causality_ok(p, node, ids_by_t, ts, n=3, seed=1) is False


# ---- restatement invariance (prereg Addendum E5 "Causality check, extended") ------------------------------
SHORT_UNITLESS = [
    "-ts_sum(ret, 5)", "adj_close / delay(adj_close, 5) - 1", "volume / ts_mean(volume, 10)",
    "ts_rank(adj_high, 10)", "-ts_corr(adj_close, volume, 10)",
    "(adj_close - ts_min(adj_low, 20)) / (ts_max(adj_high, 20) - ts_min(adj_low, 20))",
    "rank(adj_close / ts_mean(adj_close, 10))", "sign(delta(adj_close, 5))", "log(adj_high / adj_low)",
    "adj_close * volume / ts_mean(adj_close * volume, 10)", "ts_zscore(volume, 10)",
]


@pytest.mark.parametrize("expr", ["rank(adj_close)", "adj_close * volume", "ts_mean(volume, 5)", "adj_close + 1"])
def test_restatement_check_fails_on_a_level_formula(tiny, expr):
    from src.mining.evaluate import restatement_ok

    p, dates = tiny
    ts = list(dates[25:35])
    assert restatement_ok(p, parse(expr), {t: IDS for t in ts}, ts, n=3, seed=1) is False


@pytest.mark.parametrize("expr", SHORT_UNITLESS)
def test_restatement_check_passes_unitless(tiny, expr):
    from src.mining.evaluate import restatement_ok

    p, dates = tiny
    ts = list(dates[25:35])
    assert factor_at(p.view(ts[0]), IDS, parse(expr)).notna().all()   # the comparison is not over NaNs
    assert restatement_ok(p, parse(expr), {t: IDS for t in ts}, ts, n=3, seed=1) is True


def test_restatement_check_leaves_the_panel_untouched(tiny):
    from src.mining.evaluate import restatement_ok

    p, dates = tiny
    before = p.wide("adj_close").copy()
    restatement_ok(p, parse("rank(adj_close)"), {dates[30]: IDS}, [dates[30]], n=1, seed=5)
    pd.testing.assert_frame_equal(p.wide("adj_close"), before)
