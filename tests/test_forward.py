"""E7.5 forward test: record a month's target portfolios once, score realised returns later, never gated."""

import hashlib
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from src.forward import ForwardRefused, current_members, fixture_fetcher, record, score
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import make_synthetic

QUIET = lambda *_: None  # noqa: E731


def _built(tmp_path_factory, fx_cfg, name):
    from src.data.build_panel import build

    root = tmp_path_factory.mktemp(name)
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=QUIET)
    return paths


@pytest.fixture(scope="module")
def opened(tmp_path_factory, fx_cfg):
    """A fixture root whose holdout counts as opened (the lock file exists)."""
    paths = _built(tmp_path_factory, fx_cfg, "forward")
    paths.holdout_lock.write_text("{}\n", encoding="utf-8")
    return paths


@pytest.fixture(scope="module")
def june(opened, fx_cfg):
    return record(fx_cfg, opened, fixture_fetcher(opened), as_of="2021-06-30", log=QUIET)


def _targets(d):
    return pd.read_csv(d / "targets.csv")


def test_record_refuses_before_the_holdout_is_opened(tmp_path_factory, fx_cfg):
    paths = _built(tmp_path_factory, fx_cfg, "sealed")
    with pytest.raises(ForwardRefused, match="holdout"):
        record(fx_cfg, paths, fixture_fetcher(paths), as_of="2021-06-30", log=QUIET)
    assert not paths.forward.exists()


def test_record_writes_targets_that_sum_to_one_per_portfolio(opened, june, fx_cfg):
    assert june == opened.forward / "2021-06"
    t = _targets(june)
    assert list(t.columns) == ["portfolio", "id", "weight"] and {"mom", "lv", "static"} <= set(t["portfolio"])
    sums = t.groupby("portfolio")["weight"].sum()
    assert ((sums - 1.0).abs() < 1e-12).all() and (t["weight"] > 0).all()
    assert set(t["id"]) <= set(current_members(fx_cfg, opened))
    meta = json.loads((june / "meta.json").read_text(encoding="utf-8"))
    assert meta["as_of"] == "2021-06-30" and meta["n_priced"] >= fx_cfg.universe.min_eligible
    assert meta["targets_sha256"] == hashlib.sha256((june / "targets.csv").read_bytes()).hexdigest()
    led = pd.read_csv(opened.forward / "ledger.csv")
    mine = led[led["month"] == "2021-06"]
    assert set(mine["portfolio"]) == set(t["portfolio"]) and set(mine["targets_sha256"]) == {meta["targets_sha256"]}
    static = t[t["portfolio"] == "static"].set_index("id")["weight"]
    mom = t[t["portfolio"] == "mom"].set_index("id")["weight"]
    lv = t[t["portfolio"] == "lv"].set_index("id")["weight"]
    pd.testing.assert_series_equal(static.sort_index(), (0.5 * mom).add(0.5 * lv, fill_value=0.0).sort_index(),
                                   check_names=False)


def test_second_record_in_a_month_is_refused_and_changes_nothing(opened, june, fx_cfg):
    before = {f.name: f.read_bytes() for f in june.iterdir()}
    led = (opened.forward / "ledger.csv").read_bytes()
    with pytest.raises(ForwardRefused, match="already recorded"):
        record(fx_cfg, opened, fixture_fetcher(opened), as_of="2021-06-15", log=QUIET)
    assert {f.name: f.read_bytes() for f in june.iterdir()} == before
    assert (opened.forward / "ledger.csv").read_bytes() == led


def test_partial_data_writes_nothing(opened, fx_cfg):
    full = fixture_fetcher(opened)

    def few(symbols, start, end):
        data = full(symbols, start, end)
        keep = sorted(k for k in data if k != "SPY")[:5]
        return {k: data[k] for k in keep}

    with pytest.raises(ForwardRefused, match="priced"):
        record(fx_cfg, opened, few, as_of="2021-03-31", log=QUIET)
    assert not (opened.forward / "2021-03").exists() and not list(opened.forward.glob("*.tmp"))
    with pytest.raises(ForwardRefused, match="priced"):
        record(fx_cfg, opened, lambda symbols, start, end: {}, as_of="2021-03-31", log=QUIET)


def test_score_matches_hand_computed_return(opened, june, fx_cfg):
    july = record(fx_cfg, opened, fixture_fetcher(opened), as_of="2021-07-30", log=QUIET)
    sc = score(fx_cfg, opened, fixture_fetcher(opened), log=QUIET)
    assert (opened.forward / "scores.csv").exists()
    row = sc[(sc["month"] == "2021-06") & (sc["portfolio"] == "mom")].iloc[0]
    assert row["as_of"] == "2021-06-30" and row["next_as_of"] == json.loads((july / "meta.json").read_text("utf-8"))["as_of"]
    prices = opened.snapshot_dir("fixture") / "raw" / "prices"
    w = _targets(june)
    w = w[w["portfolio"] == "mom"].set_index("id")["weight"]
    rets = {}
    for i in w.index:                                     # straight from the raw files, without the module
        px = pd.read_csv(prices / f"{i}.csv", parse_dates=["Date"]).set_index("Date")["Adj Close"]
        px = px.loc[:row["next_as_of"]].dropna()
        rets[i] = px.iloc[-1] / px.loc[:"2021-06-30"].iloc[-1] - 1
    assert row["ret"] == pytest.approx(float((w * pd.Series(rets)).sum()), abs=1e-12)
    assert row["n_months_so_far"] == 1 and pd.notna(row["ew_ret"]) and pd.notna(row["spy_ret"])
    assert set(sc["month"]) == {"2021-06"}                 # July has no later record yet, so it is not scored


def test_confirmed_formula_gets_its_own_portfolio(opened, fx_cfg):
    d = opened.runs / "mining_confirm" / "abcdabcdabcdabcd"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({
        "hash": "abcdabcdabcdabcd", "snapshot_id": "fixture",
        "items": [{"expr": "-ts_sum(ret, 21)", "hash": "1111222233334444", "confirmed": True},
                  {"expr": "-ts_mean(ret, 5)", "hash": "5555666677778888", "confirmed": False}]}), encoding="utf-8")
    aug = record(fx_cfg, opened, fixture_fetcher(opened), as_of="2021-08-31", log=QUIET)
    t = _targets(aug)
    assert "f_1111222233334444" in set(t["portfolio"]) and "f_5555666677778888" not in set(t["portfolio"])
    assert abs(t[t["portfolio"] == "f_1111222233334444"]["weight"].sum() - 1.0) < 1e-12


def test_forward_never_writes_the_trial_ledger(opened):
    assert not opened.ledger.exists()


def test_cli_forward_record_and_score_fixture(tmp_path_factory, fx_cfg, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    paths = _built(tmp_path_factory, fx_cfg, "forward_cli")
    paths.holdout_lock.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    r = CliRunner().invoke(app, ["forward", "record", "--fixture", "--as-of", "2021-10-29"])
    assert r.exit_code == 0, r.output
    assert (paths.forward / "2021-10" / "targets.csv").exists() and "2021-10" in r.output
    r = CliRunner().invoke(app, ["forward", "score", "--fixture"])
    assert r.exit_code == 0 and "scores.csv" in r.output


def test_cli_forward_refusal_prints_through_a_pipe(fx_built):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    r = subprocess.run([sys.executable, "run_lab.py", "forward", "record", "--fixture"], cwd=REPO, capture_output=True,
                       env={**env, "FACTOR_LAB_FIXTURE_ROOT": str(fx_built.root)}, timeout=300)
    out = r.stdout.decode("utf-8") + r.stderr.decode("utf-8")
    assert r.returncode != 0 and "holdout" in out and "ยังไม่ได้เปิด" in out
