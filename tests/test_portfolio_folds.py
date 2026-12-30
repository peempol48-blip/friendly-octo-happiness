"""Annual exploratory portfolios must never select a strategy or learn from the test year."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.engine import INVESTABLE, MarketData
from tools import portfolio_folds as pf


def calendar():
    d = pd.date_range("2001-01-31", "2018-12-31", freq="ME")
    return pd.DataFrame(dict(decision=d[:-1], holding=d[1:], state="up_calm", quarter=d[1:].quarter))


def test_full_years_only():
    data = calendar()
    windows = list(pf.splits(data, "2019-01-01"))
    assert [y for y, _, _ in windows] == list(range(2007, 2019))
    assert [len(tr) for _, tr, _ in windows] == list(range(60, 193, 12))
    for y, train, test in windows:
        assert train.holding.min().year == 2002 and train.holding.max() == test.decision.min()
        assert all(test.holding.dt.year == y) and len(test) == 12
    for invalid in (data.drop(index=81), pd.concat([data, data.tail(1)])):
        with pytest.raises(ValueError):
            list(pf.splits(invalid, "2019-01-01"))
    with pytest.raises(ValueError):
        list(pf.splits(data, "2018-12-01"))


def test_portfolio_predictions_frozen_and_sparse_groups_skipped(monkeypatch):
    data = calendar()
    data["value"] = 0.01
    data.loc[data.holding == "2007-01-31", "state"] = "down_stress"
    md = MarketData(None, pd.DataFrame(), pd.DataFrame({"status": ["terminated"]}), pd.DatetimeIndex([]))
    cfg = SimpleNamespace(holdout_start="2019-01-01")
    calls = []

    def fake(dev, config, rows):
        assert dev.status.empty
        calls.append(len(rows))
        return {m: (rows.assign(net=rows.value), -0.1) for m in INVESTABLE}

    monkeypatch.setattr(pf, "simulate_window", fake)
    annual, months = pf.evaluate(md, cfg, data)
    assert calls == [n for i in range(12) for n in (60 + 12 * i, 12)]
    assert len(annual) == 48 and len(months) == 576
    assert annual.test_return.iloc[0] == pytest.approx(1.01**12 - 1)
    assert months.conditional.isna().sum() == 4
    data.loc[data.holding.dt.year == 2007, "value"] = -0.15
    _, changed = pf.evaluate(md, cfg, data)
    for col in ("unconditional", "conditional"):
        pd.testing.assert_series_equal(months[col][:48], changed[col][:48])
        assert not np.allclose(months[col][48:96], changed[col][48:96])
    md.allow_holdout = True
    with pytest.raises(ValueError):
        pf.evaluate(md, cfg, data)


def test_stale_view_refused(tmp_path):
    from src.app_folds import load_folds

    ctx = SimpleNamespace(paths=SimpleNamespace(reports=tmp_path), fixture=False, data_stale=True)
    d = tmp_path / "lab_check"
    d.mkdir()
    (d / "status.json").write_text('{"viewing_ready":true}')
    with pytest.raises(ValueError, match="Stale"):
        load_folds(ctx, None)
