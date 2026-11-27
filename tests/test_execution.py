"""S7 execution: missing open, accounting identity, termination + haircut, cost scaling, cash."""

import numpy as np
import pandas as pd
import pytest

from src.execution import AccountingError, SimInputs, simulate


def _inputs(opens, closes, rate=0.0, exit_idx=None, exit_px=None):
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes, dtype=float)
    d, n = closes.shape
    dates = pd.bdate_range("2020-01-01", periods=d)
    return SimInputs(dates=dates, ids=[f"X{i}" for i in range(n)], adj_open=opens, adj_close=closes,
                     cash_rate=np.full(d, rate),
                     exit_idx=np.full(n, -1) if exit_idx is None else np.asarray(exit_idx),
                     exit_price=np.full(n, np.nan) if exit_px is None else np.asarray(exit_px, dtype=float))


def test_buy_and_hold_drift_and_nav_identity():
    # day0 = decision T (cash 1.0); day1 = T+1 open trade into 50/50
    o = [[10, 20], [10, 20], [11, 18], [12, 18]]
    c = [[10, 20], [10, 20], [11, 18], [12, 18]]
    res = simulate(_inputs(o, c), rebalances={0: np.array([0.5, 0.5])}, cost_bps=0.0, haircut=0.0)
    nav = res.nav
    assert nav.iloc[0] == pytest.approx(1.0)
    assert nav.iloc[1] == pytest.approx(1.0)
    assert nav.iloc[3] == pytest.approx(0.5 * 12 / 10 + 0.5 * 18 / 20)
    assert res.turnover.iloc[0] == pytest.approx(0.5)  # from all-cash to fully invested: 1/2 * 1.0


def test_costs_are_charged_and_buys_scaled_to_cash():
    o = [[10, 10], [10, 10], [10, 10]]
    c = [[10, 10], [10, 10], [10, 10]]
    res = simulate(_inputs(o, c), rebalances={0: np.array([0.5, 0.5])}, cost_bps=100.0, haircut=0.0)
    # buys need 1.0 * (1 + 1%) > cash 1.0 -> scaled to 1/1.01
    assert res.cash.iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert res.nav.iloc[1] == pytest.approx(1.0 / 1.01)
    assert res.costs_total == pytest.approx(1.0 - 1.0 / 1.01)


def test_missing_open_defers_trade_and_holds_cash():
    o = [[10, 10], [10, np.nan], [10, 10], [10, 10]]
    c = [[10, 10], [10, 10], [10, 10], [10, 10]]
    res = simulate(_inputs(o, c), rebalances={0: np.array([0.5, 0.5])}, cost_bps=0.0, haircut=0.0)
    assert res.cash.iloc[1] == pytest.approx(0.5)            # X1 not bought on day 1
    assert res.shares.iloc[1]["X1"] == pytest.approx(0.0)
    assert res.shares.iloc[2]["X1"] == pytest.approx(0.05)   # bought at next available open (0.5 / 10)
    assert res.cash.iloc[2] == pytest.approx(0.0, abs=1e-12)
    fills = res.fills
    assert set(fills.loc[fills["id"] == "X1", "date"]) == {res.nav.index[2]}


def test_termination_exits_at_last_close_with_haircut_and_holds_cash():
    # X1 last price on day 2 (close 20), exit on day 3 = first missing day
    o = [[10, 20], [10, 20], [10, 20], [10, np.nan], [10, np.nan]]
    c = [[10, 20], [10, 20], [10, 20], [10, np.nan], [10, np.nan]]
    inp = _inputs(o, c, exit_idx=[-1, 3], exit_px=[np.nan, 20.0])
    base = simulate(inp, rebalances={0: np.array([0.5, 0.5])}, cost_bps=0.0, haircut=0.0)
    stress = simulate(inp, rebalances={0: np.array([0.5, 0.5])}, cost_bps=0.0, haircut=-0.30)
    assert base.shares.iloc[3]["X1"] == 0.0
    assert base.cash.iloc[4] == pytest.approx(0.5)
    assert stress.cash.iloc[4] == pytest.approx(0.5 * 0.7)
    assert stress.nav.iloc[4] == pytest.approx(0.5 + 0.35)


def test_gap_is_valued_at_last_close_without_trading():
    o = [[10], [10], [np.nan], [np.nan], [12]]
    c = [[10], [10], [np.nan], [np.nan], [12]]
    res = simulate(_inputs(o, c), rebalances={0: np.array([1.0])}, cost_bps=0.0, haircut=0.0)
    assert res.nav.iloc[2] == pytest.approx(1.0) and res.nav.iloc[3] == pytest.approx(1.0)
    assert res.nav.iloc[4] == pytest.approx(1.2)
    assert len(res.fills) == 1


def test_cash_accrues_dtb3_of_previous_day():
    o = c = [[10], [10], [10], [10]]
    res = simulate(_inputs(o, c, rate=0.0252), rebalances={0: np.array([0.0])}, cost_bps=0.0, haircut=0.0)
    assert res.nav.iloc[3] == pytest.approx((1 + 0.0252 / 252) ** 3)


def test_accounting_identity_failure_stops_the_run(monkeypatch):
    import src.execution as ex

    o = c = [[10], [10], [11]]
    monkeypatch.setattr(ex, "_CORRUPT_FOR_TEST", True)
    with pytest.raises(AccountingError):
        simulate(_inputs(o, c), rebalances={0: np.array([1.0])}, cost_bps=0.0, haircut=0.0)


def test_nav_does_not_depend_on_unused_id_columns():
    """Adding never-held names must leave every NAV bit-identical (G0 determinism compares runs whose
    id lists differ only by such names)."""
    rng = np.random.default_rng(11)
    d, n_held, n_extra = 60, 40, 300
    px = 50 * np.cumprod(1 + rng.normal(0, 0.02, (d, n_held + n_extra)), axis=0)
    w = rng.uniform(0.5, 1.5, n_held)
    w /= w.sum()
    small = simulate(_inputs(px[:, :n_held], px[:, :n_held], rate=0.02),
                     rebalances={0: w, 20: w[::-1].copy()}, cost_bps=7.0, haircut=0.0)
    # interleave the unused names between held ones (sorted ids put a new name anywhere)
    order = rng.permutation(n_held + n_extra)
    held_pos = np.sort(order[:n_held])
    cols = np.empty(n_held + n_extra, dtype=int)
    cols[held_pos] = np.arange(n_held)
    cols[np.setdiff1d(np.arange(n_held + n_extra), held_pos)] = np.arange(n_held, n_held + n_extra)
    pxw = px[:, cols]
    wide_w = np.zeros(n_held + n_extra)
    wide_w[held_pos] = w
    wide_w2 = np.zeros(n_held + n_extra)
    wide_w2[held_pos] = w[::-1]
    big = simulate(_inputs(pxw, pxw, rate=0.02), rebalances={0: wide_w, 20: wide_w2}, cost_bps=7.0, haircut=0.0)
    assert np.array_equal(small.nav.values, big.nav.values)
    assert np.array_equal(small.cash.values, big.cash.values)
