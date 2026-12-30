import numpy as np
import pandas as pd
import pytest

from src.execution import simulate
from tests.test_execution import _inputs
from tools.yearly_review import annual_table, walk_forward


def history():
    calendar = pd.date_range("2000-12-31", periods=85, freq="ME")
    return pd.DataFrame(dict(decision=calendar[:-1], holding=calendar[1:], state="up_calm",
                             mom=np.arange(84) / 100, lv=-np.arange(84) / 100))


def test_annual_windows_use_past_only_and_do_not_select_test_years():
    data = history()
    result = walk_forward(data, "2008-01-01", "2007-01-01")
    assert len(result) == 48
    assert set(result.train_months) == {60, 72}
    assert (result.train_end <= result.decision).all()
    assert list(result.groupby(["year", "factor"]).holding.nunique()) == [12] * 4
    data.loc[60:, "mom"] = -0.99
    changed = walk_forward(data, "2008-01-01", "2007-01-01")
    pd.testing.assert_series_equal(result.estimate[:24], changed.estimate[:24])
    assert not result.estimate[24:].equals(changed.estimate[24:])
    assert result.iloc[0].prior_matches == 15
    assert result.iloc[0].estimate == pytest.approx(np.mean([12*y+m for y in range(5) for m in range(3)]) / 100)


def test_no_seasonal_evidence_is_not_a_zero_return():
    data = history()
    data.loc[60, "state"] = "down_stress"
    result = walk_forward(data, "2008-01-01", "2007-01-01")
    no_history = result[result.prior_matches == 0]
    assert len(no_history) == 2 and no_history.estimate.isna().all()
    assert not no_history.scored.any() and no_history.baseline_error.isna().all()
    summary = annual_table(result)
    assert summary[summary.year == 2006].scored.eq(11).all()
    assert summary[summary.year == 2007].down.eq(0).all()


def test_years_reject_missing_month_duplicate_and_holdout():
    data = history()
    for bad in (data.drop(10), pd.concat([data, data.iloc[[10]]])):
        with pytest.raises(ValueError, match="misaligned"):
            walk_forward(bad, "2008-01-01", "2007-01-01")
    with pytest.raises(ValueError, match="holdout"):
        walk_forward(data, "2007-01-01", "2006-01-01")


@pytest.mark.parametrize("cost", [0, 7])
def test_retry_unfunded_buy_once_delayed_sale_settles(cost):
    opens = np.full((6, 2), 10.0)
    closes = opens.copy()
    opens[2:4, 0] = np.nan
    result = simulate(_inputs(opens, closes), {0: np.array([1., 0.]), 1: np.array([0., 1.])}, cost, 0, retry_unfunded=True)
    assert result.shares.iloc[4, 1] > 0.09
    assert result.cash.iloc[-1] == pytest.approx(0, abs=1e-10)
    assert not result.fills.notional.eq(0).any()
    assert result.nav.iloc[-1] == pytest.approx(1 - result.costs_total)


def test_new_rebalance_cancels_cash_waiting_order():
    opens = np.full((5, 2), 10.0)
    opens[2, 0] = np.nan
    result = simulate(_inputs(opens, np.full_like(opens, 10.0)),
                      {0: np.array([1., 0.]), 1: np.array([0., 1.]), 2: np.zeros(2)}, 0, 0, retry_unfunded=True)
    assert result.shares.iloc[-1].sum() == 0 and result.cash.iloc[-1] == pytest.approx(1)
    assert not result.fills.id.eq("X1").any()


def test_fee_scaling_alone_never_triggers_another_buy():
    opens = np.full((5, 2), 10.0)
    orders = {0: np.array([0.5, 0.5])}
    a = simulate(_inputs(opens, opens, rate=0.01), orders, 7, 0)
    b = simulate(_inputs(opens, opens, rate=0.01), orders, 7, 0, retry_unfunded=True)
    pd.testing.assert_frame_equal(a.fills, b.fills)
    pd.testing.assert_series_equal(a.nav, b.nav)


def test_partial_buy_waits_when_the_other_open_is_missing_too():
    opens = np.full((6, 2), 10.0)
    opens[2, 0] = np.nan
    opens[3, 1] = np.nan
    orders = {0: np.array([0.5, 0.0]), 1: np.array([0.0, 1.0])}
    result = simulate(_inputs(opens, np.full_like(opens, 10)), orders, 0, 0, retry_unfunded=True)
    assert result.cash.tolist() == pytest.approx([1, 0.5, 0, 0.5, 0, 0])
    assert result.shares.iloc[-1, 1] == pytest.approx(0.1)
    assert result.fills[result.fills.id == "X1"].notional.tolist() == pytest.approx([0.5, 0.5])


def test_comparison_uses_same_months_for_each_model():
    from tools.yearly_review import comparison

    data = history()
    data.loc[60, "state"] = "down_stress"
    data.loc[60, "mom"] = -0.99
    pred = walk_forward(data, "2008-01-01", "2007-01-01")
    comp = comparison(pred)
    inner = comp[(comp.role == "inner") & (comp.factor == "mom")].set_index("model")
    assert inner.at["estimate", "matched"] == 11 and inner.at["season", "matched"] == 12
    matched = pred[(pred.year == 2006) & (pred.factor == "mom") & pred.scored]
    assert inner.at["estimate", "baseline_mae"] == pytest.approx((matched.actual - matched.baseline).abs().mean())


def test_failed_check_replaces_stale_success(tmp_path, monkeypatch):
    import json
    import sys

    from tools import lab_check

    def fail(*args):
        raise ValueError("wrong <build>")

    monkeypatch.setattr(lab_check, "check", fail)
    monkeypatch.setattr(sys, "argv", ["lab_check", "--out", str(tmp_path)])
    (tmp_path / "status.json").write_text('{"viewing_ready":true}')
    (tmp_path / "index.html").write_text("READY")
    assert lab_check.main() == 1
    assert json.loads((tmp_path / "status.json").read_text())["viewing_ready"] is False
    html = (tmp_path / "index.html").read_text(encoding="utf8")
    assert "READY" not in html and "wrong &lt;build&gt;" in html
