"""E7.1 survivorship diagnostics: exit coverage from the universe file (dev dates only) and the label."""

import json
import re

import pandas as pd
import pytest

from src.data.survivorship import LABEL_TH, build_survivorship, exit_table, gate_labels, pair_stats


def _hand_count(u: pd.DataFrame) -> tuple[int, int]:
    """Exits counted without the module: members at a month-end that are gone at the next month-end."""
    dates = sorted(u["date"].unique())
    exits = priced = 0
    for a, b in zip(dates[:-1], dates[1:], strict=True):
        now, nxt = u[u["date"] == a], set(u.loc[u["date"] == b, "id"])
        gone = now[~now["id"].isin(nxt)]
        exits += len(gone)
        priced += int(gone["priced"].sum())
    return exits, priced


def test_exit_coverage_matches_hand_count(fx_built, fx_cfg):
    u = pd.read_parquet(fx_built.processed / "universe.parquet")
    exits, priced = _hand_count(u)
    assert exits > 0 and priced < exits          # the fixture has exits, some without prices
    s = build_survivorship(fx_cfg, fx_built)
    assert (s["exits"], s["exits_priced"]) == (exits, priced)
    assert s["exit_coverage"] == pytest.approx(priced / exits)
    assert s["by_period"]["train"]["exits"] + s["by_period"]["validation"]["exits"] == exits
    assert s["survivor_only"] is (s["exit_coverage"] < fx_cfg.research.exit_coverage_min)
    st = pd.read_parquet(fx_built.processed / "price_status.parquet")
    assert s["terminated"] == int((st["status"] == "terminated").sum())
    assert json.loads((fx_built.reports / "survivorship.json").read_text(encoding="utf-8"))["exits"] == exits


def test_exit_table_lists_each_exit_once(fx_built, fx_cfg):
    u = pd.read_parquet(fx_built.processed / "universe.parquet")
    t = exit_table(u, fx_cfg.dev_end)
    assert list(t.columns) == ["id", "last_member_date", "priced_at_exit"]
    assert len(t) == _hand_count(u)[0] and not t.duplicated(["id", "last_member_date"]).any()
    assert (t["last_member_date"] < u["date"].max()).all()      # the last month-end has no "next", so no exit


def test_no_holdout_dates_in_survivorship(fx_built, fx_cfg):
    s = build_survivorship(fx_cfg, fx_built)
    assert pd.Timestamp(s["last_date"]) < fx_cfg.holdout_start
    text = (fx_built.reports / "survivorship.json").read_text(encoding="utf-8")
    dates = [pd.Timestamp(d) for d in re.findall(r"\d{4}-\d{2}-\d{2}", text)]
    assert dates and all(d < fx_cfg.holdout_start for d in dates)


def test_label_only_when_below_threshold():
    assert gate_labels({"survivor_only": True}) == {"G1": LABEL_TH, "G5": LABEL_TH}
    assert "ทดสอบไม่ได้" in LABEL_TH
    assert gate_labels({"survivor_only": False}) == {"G1": None, "G5": None}
    assert gate_labels(None) == {"G1": None, "G5": None}


def test_pair_stats_reads_the_gap_and_the_haircut_sensitivity():
    def m(ew, spy, stress):
        return {"benchmarks": {"ew": {"gross": {"cagr": ew}}, "spy": {"cagr": spy}},
                "methods": {"static": {"net": {"sharpe_m": 0.10}, "stress_haircut": {"net_sharpe_m": stress}},
                            "both": {"net": {"sharpe_m": 0.20}, "stress_haircut": {"net_sharpe_m": 0.20}}}}

    out = pair_stats(m(0.12, 0.01, 0.10), m(0.12, 0.11, 0.10))
    assert out["ew_minus_spy_cagr"] == {"train": pytest.approx(0.11), "validation": pytest.approx(0.01)}
    assert out["stress_equals_base"] is True
    assert pair_stats(m(0.12, 0.01, 0.09), m(0.12, 0.11, 0.10))["stress_equals_base"] is False
    assert pair_stats(None, None) == {"ew_minus_spy_cagr": None, "stress_equals_base": None}


def test_banner_added_when_survivor_only(fx_built):
    from src.app_model import BANNER_EXPLAIN, BANNER_SURVIVOR, AppContext, banners

    def ctx(surv):
        return AppContext(paths=fx_built, fixture=True, runs=[], train=None, validation=None, agent_dir=None,
                          checks={"hand_trace_verified": True}, coverage={}, holdout_dir=None, survivorship=surv)

    assert banners(ctx({"survivor_only": True})) == [BANNER_SURVIVOR] and BANNER_SURVIVOR in BANNER_EXPLAIN
    assert banners(ctx({"survivor_only": False})) == [] and banners(ctx({})) == []


def test_cli_build_writes_survivorship(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(tmp_path))
    runner = CliRunner()
    assert runner.invoke(app, ["fetch", "--fixture"]).exit_code == 0
    r = runner.invoke(app, ["build", "--fixture"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "reports" / "survivorship.json").exists() and "survivorship" in r.output
