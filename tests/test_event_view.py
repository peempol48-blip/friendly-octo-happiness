import hashlib

import numpy as np
import pandas as pd
import pytest

from src.app_events import checked, load_events
from tools.event_replay import schedule


def test_calendar_uses_holding_year_for_switch():
    dates = pd.date_range("2005-12-31", periods=25, freq="ME")
    picks = {"2006": "static", "2007": "market_only"}
    reb = {k: {i: np.array([j, 1 - j]) for i in range(24)} for j, k in enumerate(picks.values())}
    decisions, months, books = schedule(dates, picks, reb, dates)
    assert len(months) == 24 and months[12].month == 1 and decisions[12].month == 12
    assert np.array_equal(books["selection"][11], books["static"][11])
    assert not np.array_equal(books["selection"][12], books["static"][12])
    with pytest.raises(ValueError):
        schedule(dates.delete(5), picks, reb, dates)


def test_no_missing_or_stale_event_display(tmp_path):
    folder = tmp_path / "event_rotation/artifacts/fixture"
    folder.mkdir(parents=True)
    (folder / "LATEST").write_text("../research")
    with pytest.raises(ValueError):
        load_events(tmp_path)
    target = folder / "report"
    target.write_bytes(b"original")
    hashes = {"report": hashlib.sha256(b"original").hexdigest()}
    assert checked(folder, "report", hashes) == b"original"
    target.write_bytes(b"stale")
    with pytest.raises(ValueError):
        checked(folder, "report", hashes)


def test_prior_leader_is_independent_of_next_open():
    from types import SimpleNamespace

    from tools.leader_audit import leader_path

    price = np.array(
        [[100.0, 100.0, 100.0], [95.0, 102.0, 104.0], [97.0, 104.0, 106.0], [99.0, 103.0, 108.0]]
    )
    data = SimpleNamespace(
        adj_close=price,
        adj_open=price.copy(),
        dates=pd.date_range("2006-01-01", periods=4),
        ids=["A", "B", "C"],
    )
    result = SimpleNamespace(
        nav=pd.Series([1.0, 1.0, 1.0, 1.0]),
        shares=pd.DataFrame([[0.004, 0.003, 0.003], [0, 0.006, 0.002], [0, 0.006, 0.002], [0, 0.006, 0.002]]),
    )
    before = leader_path(data, result, ["up"] * 4)
    assert before.iloc[0].leader == "A" and before.iloc[0].status == "rotation"
    data.adj_open[2, 0] = np.nan
    after = leader_path(data, result, ["up"] * 4)
    assert np.isnan(after.iloc[0].next_open_to_open)
    assert before.status.equals(after.status)
    data.adj_close[1, 0] = np.nan
    assert leader_path(data, result, ["up"] * 4).iloc[0].status == "missing_price"
