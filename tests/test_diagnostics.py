"""E7.4 diagnostics added after the baseline results were seen (reported, never gated) and E6.3 reporting."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, norm, skew

from src.eval.robust import mean_test, sharpe


def test_mean_test_matches_known_cases():
    r = mean_test(np.full(60, 0.01), block=6, n_boot=500, seed=1)
    assert r["mean"] == pytest.approx(0.01) and r["p_one_sided"] == 0.0 and r["n_boot"] == 500
    ps = []
    for seed in range(100):                      # a symmetric zero-mean series: p is about uniform on (0, 1)
        x = np.random.default_rng(1000 + seed).normal(0.0, 0.03, 120)
        ps.append(mean_test(x, block=6, n_boot=400, seed=seed)["p_one_sided"])
    assert abs(float(np.mean(ps)) - 0.5) < 0.1
    strong = np.random.default_rng(7).normal(0.02, 0.03, 120)       # t about 7
    assert mean_test(strong, block=6, n_boot=400, seed=3)["p_one_sided"] < 0.01


def test_psr_active_equals_direct_formula():
    from src.eval.diagnostics import psr_active

    rng = np.random.default_rng(11)
    a, b = rng.normal(0.010, 0.04, 96), rng.normal(0.006, 0.04, 96)
    d = a - b
    sr, t = sharpe(d), len(d)
    direct = norm.cdf(sr * np.sqrt(t - 1) / np.sqrt(1 - skew(d) * sr + (kurtosis(d, fisher=False) - 1) / 4 * sr**2))
    assert psr_active(a, b) == pytest.approx(float(direct), abs=1e-12)


def test_required_sharpe_reproduces_threshold():
    from src.eval.diagnostics import required_sharpe

    for t, g3, g4, star in ((119, -0.6, 4.5, 0.0103), (96, 0.1, 3.2, 0.0266), (24, 0.0, 3.0, 0.0)):
        sr = required_sharpe(t, g3, g4, star, target=0.95)
        z = (sr - star) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
        assert float(norm.cdf(z)) == pytest.approx(0.95, abs=1e-6)


def test_distinct_trials_counts_reruns_once():
    from src.eval.diagnostics import trial_counts

    methods = ["static", "market_only", "factor_only", "both", "sm_a", "sm_b", "sm_c"]
    rows = [{"run_id": rid, "period": "train", "config_hash": "c1", "experiment_type": "baseline",
             "params_json": "{}", "method": m} for rid in ("r1", "r2") for m in methods]
    rows.append({"run_id": "r3", "period": "validation", "config_hash": "c1", "experiment_type": "baseline",
                 "params_json": "{}", "method": "static"})
    assert trial_counts(pd.DataFrame(rows), "train") == {"n_trials_raw": 14, "n_trials_distinct": 7}


def test_min_detectable_ic_is_two_standard_errors():
    from src.eval.diagnostics import min_detectable_ic

    ic = pd.Series([0.02, -0.01, 0.05, 0.00, 0.03, -0.02])
    assert min_detectable_ic(ic) == pytest.approx(2 * ic.std(ddof=1) / np.sqrt(6))


def test_posthoc_file_is_labelled_and_matches_the_run_files(fx_pair, fx_cfg):
    from src.eval.diagnostics import posthoc, psr_active

    paths, tr, va = fx_pair
    out = posthoc(fx_cfg, paths, tr, va)
    disk = json.loads((va["dir"] / "diagnostics_posthoc.json").read_text(encoding="utf-8"))
    assert disk["post_hoc"] is True and "added after the result was seen" in disk["label"]
    assert disk["train_run_id"] == tr["run_id"] and disk["validation_run_id"] == va["run_id"]
    for period, run in (("train", tr), ("validation", va)):
        mr = pd.read_parquet(run["dir"] / "monthly_returns.parquet")
        mr = mr[(mr["cost_bps"] == float(fx_cfg.costs_bps.base)) & (mr["haircut"] == "base")]
        x = {m: g.sort_values("date")["excess"].to_numpy() for m, g in mr.groupby("method")}
        blk = out["periods"][period]
        assert set(blk["psr_active_vs_static"]) == {"market_only", "factor_only", "both"}
        assert blk["psr_active_vs_static"]["both"] == pytest.approx(psr_active(x["both"], x["static"]))
        m = json.loads((run["dir"] / "metrics.json").read_text(encoding="utf-8"))
        assert blk["ew_sharpe_m"] == m["benchmarks"]["ew"]["gross"]["sharpe_m"]
        assert blk["n_trials_raw"] >= blk["n_trials_distinct"] >= 7
        assert set(blk["min_detectable_ic"]) == {"mom", "lv"} and blk["required_sharpe_m_for_dsr"] > 0


def test_reusable_pair_needs_the_same_config_and_snapshot(fx_pair, fx_cfg):
    from src.runs import reusable_pair

    paths, tr, va = fx_pair
    got = reusable_pair(paths, fx_cfg)
    assert got is not None and (got[0]["run_id"], got[1]["run_id"]) == (tr["run_id"], va["run_id"])
    other = fx_cfg.model_copy(update={"seed": fx_cfg.seed + 1})
    assert reusable_pair(paths, other) is None


def test_gates_command_writes_gates_and_posthoc(fx_pair, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    paths, tr, va = fx_pair
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    r = CliRunner().invoke(app, ["gates", "--latest", "--fixture"])
    assert r.exit_code == 0, r.output
    assert (va["dir"] / "gates.json").exists() and (va["dir"] / "diagnostics_posthoc.json").exists()
    assert "G0 integrity" in r.output and "diagnostics" in r.output


def test_baseline_mode_reuses_an_existing_pair(fx_pair, fx_cfg, monkeypatch):
    """`open --mode baseline` adds no trial when a pair with this config and snapshot exists (Addendum E7.4)."""
    from typer.testing import CliRunner

    import run_lab

    paths, _tr, _va = fx_pair
    steps = []
    monkeypatch.setattr(run_lab, "_guard_real", lambda fixture: None)
    monkeypatch.setattr(run_lab, "_ctx", lambda fixture, config=None: (paths, fx_cfg))
    monkeypatch.setattr(run_lab, "_step", lambda args: steps.append(list(args)))
    monkeypatch.setattr(run_lab, "_show_runs", lambda fixture: None)
    r = CliRunner().invoke(run_lab.app, ["open", "--mode", "baseline", "--yes", "--no-app"])
    assert r.exit_code == 0, r.output
    assert steps and not any(a[0] == "backtest" for a in steps) and ["gates", "--latest"] in steps
    steps.clear()
    r = CliRunner().invoke(run_lab.app, ["open", "--mode", "baseline", "--yes", "--no-app", "--force"])
    assert r.exit_code == 0, r.output
    assert [a for a in steps if a[0] == "backtest"] == [["backtest", "--period", "train"],
                                                        ["backtest", "--period", "validation"]]
