"""E6.1 walk-forward choice of weighting method and gate WF (prereg Addendum E6.1)."""

import subprocess

import numpy as np
import pandas as pd
import pytest

from src.eval.walkforward import CANDIDATES, folds, walk_forward, walk_forward_table
from src.gates import wf_gate
from src.ledger import read_ledger, trials_in_period


def _months(start_year: int, n_years: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{start_year}-01-31", periods=12 * n_years, freq="ME")


def _noise_table(seed: int, n_years: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    m = _months(2010, n_years)
    common = rng.normal(0.006, 0.04, len(m))
    return pd.DataFrame({c: common + rng.normal(0.0, 0.01, len(m)) for c in CANDIDATES}, index=m)


def test_folds_never_put_a_test_month_in_selection():
    m = _months(2010, 6)
    fs = folds(m, min_selection_years=2)
    assert [y for y, _, _ in fs] == [2012, 2013, 2014, 2015]
    for y, sel, test in fs:
        assert sel.max() < test.min() and set(test.year) == {y} and set(sel.year) == set(range(2010, y))
        assert len(test) == 12


def test_selection_never_uses_the_test_year(fx_cfg):
    t = _noise_table(1)
    t["both"] = t["static"] - 0.01                      # worse than static in every year ...
    t.loc[t.index.year == 2014, "both"] = t.loc[t.index.year == 2014, "static"] + 0.20   # ... except 2014
    res = walk_forward_table(t, fx_cfg, min_selection_years=2)
    assert res["chosen"]["2014"] != "both"              # 2014's own returns cannot pick the method for 2014
    assert res["chosen"]["2015"] == "both"              # they can for 2015


def test_tie_prefers_static(fx_cfg):
    t = _noise_table(2)
    for c in CANDIDATES:
        t[c] = t["static"]
    res = walk_forward_table(t, fx_cfg, min_selection_years=2)
    assert set(res["chosen"].values()) == {"static"} and res["mean_diff"] == 0.0
    assert wf_gate(fx_cfg, res)["pass"] is False


def test_planted_winner_passes_and_noise_rarely_does(fx_cfg):
    t = _noise_table(3)
    t["market_only"] = t["static"] + 0.005 + np.random.default_rng(9).normal(0, 0.001, len(t))
    res = walk_forward_table(t, fx_cfg, min_selection_years=2)
    assert set(res["chosen"].values()) == {"market_only"}
    assert res["mean_diff"] == pytest.approx(0.005, abs=0.0005) and res["gate"]["pass"] is True
    assert len(res["halves"]) == 2 and res["n_months"] == 72
    passes = sum(walk_forward_table(_noise_table(100 + s), fx_cfg, min_selection_years=2)["gate"]["pass"]
                 for s in range(40))
    assert passes <= 10                                 # under no skill the gate passes at about its nominal rate


def test_single_method_walk_forwards_are_reported(fx_cfg):
    res = walk_forward_table(_noise_table(4), fx_cfg, min_selection_years=2)
    assert set(res["single"]) == {"market_only", "factor_only"}
    assert all({"mean_diff", "p_one_sided", "chosen"} <= set(v) for v in res["single"].values())


def test_wf_gate_rules(fx_cfg):
    ok = {"mean_diff": 0.002, "p_one_sided": 0.04, "halves": [0.001, 0.003]}
    assert wf_gate(fx_cfg, ok)["pass"] is True
    assert wf_gate(fx_cfg, {**ok, "p_one_sided": 0.10})["pass"] is False          # p must be < 0.10
    assert wf_gate(fx_cfg, {**ok, "halves": [0.004, -0.001]})["pass"] is False
    assert wf_gate(fx_cfg, {**ok, "mean_diff": 0.0})["pass"] is False
    assert wf_gate(fx_cfg, {"mean_diff": None, "p_one_sided": None, "halves": []})["pass"] is False


def test_second_call_adds_no_ledger_row_and_train_n_is_untouched(fx_pair, fx_cfg):
    paths, tr, va = fx_pair
    n_train = trials_in_period(paths.ledger, "train")[0]
    n_val = trials_in_period(paths.ledger, "validation")[0]
    # fx_pair is shared: another test may already have run the walk-forward of this pair
    before = len(read_ledger(paths.ledger))
    res = walk_forward(fx_cfg, paths, tr, va)
    led = read_ledger(paths.ledger)
    assert len(led) == before + (0 if res["reused"] else 1)
    rows = led[(led["experiment_type"] == "walkforward_methods")
               & (led["run_id"] == f"wf_{tr['run_id']}__{va['run_id']}")]
    assert len(rows) == 1 and rows.iloc[0]["period"] == "walkforward"            # one row per run pair, ever
    assert float(rows.iloc[0]["net_sharpe_m"]) == pytest.approx(res["sharpe_diff_m"])
    assert res["test_years"] == ["2017", "2018", "2019"] and (res["dir"] / "result.json").exists()
    n_now = len(read_ledger(paths.ledger))
    again = walk_forward(fx_cfg, paths, tr, va)
    assert len(read_ledger(paths.ledger)) == n_now and again["reused"] is True
    assert again["mean_diff"] == res["mean_diff"]
    assert trials_in_period(paths.ledger, "train")[0] == n_train
    assert trials_in_period(paths.ledger, "validation")[0] == n_val


def test_cli_walkforward_fixture(fx_pair, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    paths, _tr, _va = fx_pair
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    r = CliRunner().invoke(app, ["walkforward", "--fixture"])
    assert r.exit_code == 0, r.output
    assert "WF" in r.output and "2017" in r.output


def test_real_walkforward_refuses_without_addendum_e6(clean_repo, tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner

    from run_lab import app

    def git(*a):
        subprocess.run(["git", *a], cwd=clean_repo, check=True, capture_output=True)

    (clean_repo / "human_checks.yaml").write_text(yaml.safe_dump(
        {"prereg_approved": True, "ticker_map_confirmed": True, "coverage_accepted": True}), encoding="utf-8")
    (clean_repo / "prereg.md").write_text("# prereg\n\n## Addendum E5\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "checks")
    git("tag", "prereg-v1")
    monkeypatch.setenv("FACTOR_LAB_REAL_ROOT", str(tmp_path / "real"))
    r = CliRunner().invoke(app, ["walkforward"])
    assert r.exit_code != 0 and "Addendum E6" in r.output
