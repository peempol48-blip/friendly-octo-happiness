import json
import shutil
from dataclasses import replace

import pandas as pd
import pytest

from src.config import config_hash
from src.engine import load_dev_data
from src.manifest import sha256_file
from tools.season_readiness import check_pair, observations, report, schedule, summarize, verify_build


@pytest.fixture
def cli_build(fx_built, fx_cfg, tmp_path):
    # The CLI writes the manifest after build(). Keep the shared session fixture untouched.
    paths = replace(fx_built, root=tmp_path)
    paths.data.mkdir(parents=True, exist_ok=True)
    for name in ("overrides.csv", "ticker_map.csv"):
        if (fx_built.data / name).exists():
            shutil.copy(fx_built.data / name, paths.data)
    shutil.copytree(fx_built.processed, paths.processed)
    files = [*paths.processed.glob("*.parquet"), paths.processed / "build_manifest.json"]
    manifest = dict(config_hash=config_hash(fx_cfg), snapshot_id=fx_cfg.data.snapshot_id,
                    outputs={p.name: sha256_file(p) for p in files})
    (paths.processed / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return paths


def test_fixture_does_not_run_trials(cli_build):
    result = report(cli_build)
    assert result["fixture"]
    assert result["periods"]["train"]["months"] == 23
    va = result["periods"]["validation"]
    assert va["months"] == 24 and va["g3a_sample_blocked"]
    assert "g5_coverage_blocked" not in va
    assert [q["months"] for q in va["quarter"]] == [6] * 4
    assert not cli_build.runs.exists()
    json.dumps(result, allow_nan=False)


def test_december_decision_counts_for_next_january(fx_built, fx_cfg):
    md = load_dev_data(fx_cfg, fx_built)
    frame = observations(md, fx_cfg)
    row = frame[frame.period == "validation"].iloc[0]
    assert row.decision == pd.Timestamp("2017-12-29")
    assert (row.month, row.year, row.quarter) == (1, 2018, 1)
    assert row.coverage == md.universe.loc[md.universe.date == row.decision, "priced"].mean()
    assert frame.holding.is_unique


def test_gate_limits_include_equality_and_episodes(fx_cfg):
    n = fx_cfg.gates.state_min_months
    count = fx_cfg.gates.state_min_episodes
    records = []
    for period in ("train", "validation"):
        trends = ["up", "down"] * (count - 1) + ["up"] * (n - count + 1) + ["down"] * (n - count + 1)
        if period == "validation":
            trends.sort()
        for i, trend in enumerate(trends):
            t = pd.Timestamp("2000-01-01") + pd.DateOffset(months=i)
            records.append(dict(period=period, holding=t, month=t.month, year=t.year, quarter=t.quarter,
                                stress=False, down=trend == "down", trend=trend, coverage=0.5))
    cfg = fx_cfg.model_copy(update={"mining": fx_cfg.mining.model_copy(update={"min_coverage": 0.5})})
    frame = pd.DataFrame(records)
    r = summarize(frame, cfg)
    assert not r["train"]["g5_coverage_blocked"]
    assert not r["train"]["g3a_sample_blocked"]
    assert r["validation"]["g3a_sample_blocked"]
    assert not r["validation"]["year"][0]["both_trends_observed"]
    assert r["validation"]["trends"]["down"]["short_episodes"] == count - 1
    frame.loc[0, "coverage"] = 0
    assert summarize(frame, cfg)["train"]["g5_coverage_blocked"]


def test_no_holdout_or_missing_month(fx_built, fx_cfg):
    md = load_dev_data(fx_cfg, fx_built)
    with pytest.raises(ValueError, match="Development only"):
        schedule(md, fx_cfg, "holdout")
    with pytest.raises(ValueError, match="Development only"):
        observations(replace(md, allow_holdout=True), fx_cfg)
    md.universe = md.universe[md.universe.date != md.month_ends[5]]
    with pytest.raises(ValueError, match="Missing"):
        schedule(md, fx_cfg, "train")


def test_conflicting_membership_fails(fx_built, fx_cfg):
    md = load_dev_data(fx_cfg, fx_built)
    md.universe["priced"] = ~md.universe.priced
    with pytest.raises(ValueError, match="disagree"):
        observations(md, fx_cfg)
    md.universe = pd.concat([md.universe, md.universe.iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        observations(md, fx_cfg)


def test_unverified_build_fails(cli_build, fx_cfg):
    (cli_build.processed / "build_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified"):
        verify_build(cli_build, fx_cfg)


def test_verify_current_pair_and_reject_changed_output(fx_pair, fx_cfg, tmp_path):
    built, tr, va = fx_pair
    paths = replace(built, root=tmp_path)
    paths.data.mkdir(parents=True, exist_ok=True)
    for name in ("overrides.csv", "ticker_map.csv"):
        if (built.data / name).exists():
            shutil.copy(built.data / name, paths.data)
    paths.processed.mkdir(parents=True)
    shutil.copy(built.processed / "build_manifest.json", paths.processed)
    for run in (tr, va):
        shutil.copytree(run["dir"], paths.runs / run["run_id"])
    frame = observations(load_dev_data(fx_cfg, built), fx_cfg)
    verified = check_pair(paths, fx_cfg, frame)
    assert verified["train"]["subperiod_months"] == [11, 12]
    assert verified["validation"]["subperiod_months"] == [12, 12]
    (paths.runs / va["run_id"] / "state_table.csv").write_text("changed")
    with pytest.raises(ValueError, match="Unverified output"):
        check_pair(paths, fx_cfg, frame)


def test_no_pair_does_not_launch_baseline(cli_build, fx_cfg):
    with pytest.raises(ValueError, match="baseline pair"):
        check_pair(cli_build, fx_cfg, None)
    assert not cli_build.runs.exists()
