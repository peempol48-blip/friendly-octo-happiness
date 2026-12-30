import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rotation.clock import Clock
from rotation.config import load_config
from rotation.controls import compare_calendar, stress_grid
from rotation.knowledge import cases
from rotation.models import fold, summarize_policy, without_family
from rotation.watch import classify, policy_score, timing


@pytest.mark.parametrize(
    "tag,args,kw",
    [
        ("rotation", (-0.05, [0.01, 0.02], 0, 0, 0), {}),
        ("selloff", (-0.05, [-0.03, -0.02], 0, 0, -0.02), {}),
        ("spillover", (0, [0.01], 0, 0, 0), {"linked": True}),
        ("rebound", (0.03, [0.01], 0, -0.04, 0.01), {}),
        ("narrow", (0.03, [-0.01], 0, 0, 0.01), {}),
        ("gap", (0.03, [0.01], -0.05, 0, 0.01), {}),
        ("unpriced", (np.nan, [0.01], 0, 0, 0.01), {}),
        ("overlap", (0, [0.01], 0, 0, 0), {"overlap": True}),
        ("identity", (0, [0.01], 0, 0, 0), {"identity": True}),
        ("novel", (0, [0.01], 0, 0, 0), {"novel": True}),
    ],
)
def test_scenarios(tag, args, kw):
    assert tag in classify(*args, **kw)
    assert not classify(0.001, [0.005], 0, 0, 0.001)


def test_complete_calendar_negative_and_late_controls():
    dates = pd.date_range("2020-01-01", periods=8)
    days = pd.DataFrame({"date": dates, "price_valid": True, "price_signal": [1, 0, 1, 0, 1, 1, 0, 0]})
    ref = pd.DataFrame(
        {"date": dates, "event": [1, 1, 0, 1, 1, 0, 0, 0], "feed_ok": [1, 1, 1, 1, 0, 1, 1, 1]}
    )
    matched, r = compare_calendar(days, ref)
    assert matched.result.tolist() == [
        "on_time",
        "late",
        "matched_late",
        "missed",
        "unavailable",
        "false_alarm",
        "quiet",
        "quiet",
    ]
    assert (
        r["false_per_100"] == 25
        and r["unscorable_events"] == 1
        and r["on_time_rate"] == pytest.approx(1 / 3)
    )
    assert (
        timing(2, 3) == "late"
        and timing(2, None) == "missed"
        and timing(2, None, False) == "unavailable"
    )
    with pytest.raises(ValueError):
        compare_calendar(days, ref.iloc[:-1])
    with pytest.raises(ValueError):
        compare_calendar(days, pd.concat([ref, ref.iloc[:1]]))


def test_no_free_points_for_silence_or_future_data():
    df = pd.DataFrame(
        {
            "cluster": ["a", "b"],
            "status": ["Abstain", "Abstain"],
            "reason": ["ood", "ood"],
            "valid_input": [True, True],
            "ood_status": ["unknown_or_distant", "unknown_or_distant"],
            "p_net_excess": [np.nan, np.nan],
            "net": [0.1, -0.1],
        }
    )
    assert policy_score(df)["status"] == "NO_SUPPORT" and policy_score(df)["brier"] is None
    df.loc[0, ["status", "reason", "ood_status", "p_net_excess"]] = [
        "Wait",
        "probability",
        "in_scope",
        0.2,
    ]
    r = summarize_policy(df)
    assert r["policy"] == "Mixed" and r["ood_coverage"] == r["abstain_rate"] == 0.5
    assert policy_score(df)["brier"] == pytest.approx(0.64)
    df["valid_input"] = False
    assert summarize_policy(df)["ood_coverage"] is None


def test_late_label_cannot_reach_training_or_retrieval():
    cfg = load_config("configs/fixture.yaml", "fixture")
    clock = Clock(cfg)
    start, end = clock.bounds(cfg.splits.train)
    x = pd.DataFrame(
        {
            "cluster": ["old", "current"],
            "key": ["a", "b"],
            "checkpoint": [start + 1, start + 40],
            "family": "competition",
            "scope": "firm",
            "security_id": "A",
            "offset": 0,
            "supplier": 0,
            "competitor": 1,
            "headline": "competition",
            "valid_input": True,
        }
    )
    y = pd.DataFrame(
        {
            "key": ["a", "b"],
            "entry": [start + 2, start + 41],
            "exit": [start + 3, start + 42],
            "excess": [0.1, 0.2],
            "available_session": [start + 39, start + 42],
            "horizon": 1,
        }
    )
    assert cases(x, y, cfg, clock, 1).cases.tolist() == ["", ""]
    y.loc[0, "available_session"] = start + 10
    assert cases(x, y, cfg, clock, 1).cases.tolist() == ["", "old"]
    y.loc[0, "available_session"] = end
    assert fold(x.merge(y, on="key"), clock, cfg, cfg.splits.train).key.tolist() == ["b"]
    assert without_family(x).equals(without_family(x.assign(family="changed", headline="changed")))


def test_no_same_close_or_fictitious_sale():
    s = stress_grid([5, 10, 20, 50])
    assert len(s) == 144 and np.allclose(
        s.before_trade, 0.1 * (1 + s.shock) * (1 + s.gap) + 0.9 * 1.01 - 1
    )
    assert np.allclose(s.loc[s.shock.eq(-0.15) & s.gap.eq(0), "before_trade"], -0.006)
    assert np.allclose(s.loc[s.shock.eq(-0.05) & s.gap.eq(0), "before_trade"], 0.004)
    assert s.loc[~s.filled, "difference"].eq(0).all()
    assert s.loc[s.filled & s.next_move.gt(0), "difference"].lt(0).all()


def test_reconcile_evidence():
    root = Path("artifacts/fixture")
    folder = root / (root / "LATEST").read_text().strip()
    audit = json.loads((folder / "event_review.json").read_text())
    log = pd.read_parquet(folder / "stress_decisions.parquet")
    days = pd.read_parquet(folder / "event_days.parquet")
    m = audit["monitor"]
    assert m["sessions"] == days.session.nunique() == len(days)
    assert days.session.diff().dropna().eq(1).all()
    assert m["reference_events"] == sum(m[k] for k in ("on_time", "late", "missed"))
    assert m["false_alarm_rate"] is None and len(m["cells"]) == 12
    assert audit["diagnostic"]["verdict"] == "SIMULATED_ONLY"
    assert set(audit["diagnostic"]["by_type"]) == {"original", "gate_off", "no_family"}
    for (h, f), g in log.groupby(["horizon", "family"]):
        row = audit["stress"][str(h)][f]
        assert row["counts"] == g.status.value_counts().to_dict()
        assert row["decisions"] == len(g) and row["development_folds"] > 0
        assert g.cases.eq("").all()
