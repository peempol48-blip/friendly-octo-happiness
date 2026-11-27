import numpy as np
import pandas as pd
import pytest

from src.handtrace import HandTraceError, export_handtrace
from tests.fixtures.make_synthetic import SPECIAL


def test_handtrace_exports_three_roles_that_recompute_by_hand(fx_built, fx_cfg):
    out = export_handtrace(fx_cfg, fx_built, "2017-06-30", 3)
    s = pd.read_csv(out / "summary.csv")
    assert list(s["role"]) == ["highest_liquidity", "median_liquidity", "later_terminates"]
    assert s.loc[s.role == "later_terminates", "id"].item() == SPECIAL["terminated"]
    assert (out / "INSTRUCTIONS.md").exists() and (out / "run_manifest.json").exists()
    for r in s.itertuples():
        px = pd.read_csv(out / f"{r.id}_prices.csv")
        assert px["date"].iloc[-1] == "2017-06-30"
        a = px["adj_close"].to_numpy()
        assert r.mom == pytest.approx(a[-1 - 21] / a[-1 - 252] - 1)
        rets = a[1:] / a[:-1] - 1
        assert r.lv == pytest.approx(-np.std(rets[-63:], ddof=1))
        assert r.p_t_minus_21 == pytest.approx(a[-22]) and r.p_t_minus_252 == pytest.approx(a[-253])


def test_handtrace_snaps_to_month_end_and_rejects_dates_outside_universe(fx_built, fx_cfg):
    out = export_handtrace(fx_cfg, fx_built, "2017-07-15", 2)
    assert out.name == "2017-06-30"
    with pytest.raises(HandTraceError):
        export_handtrace(fx_cfg, fx_built, "2010-12-31", 3)
    with pytest.raises(HandTraceError):
        export_handtrace(fx_cfg, fx_built, "2020-06-30", 3)
