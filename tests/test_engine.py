"""M2 engine tests: future_corruption, eligibility, accounting, determinism, states, ledger, G0."""

import json

import numpy as np
import pandas as pd
import pytest

from src.engine import decision_dates, load_dev_data, run_core
from src.ledger import read_ledger
from src.weights import DYNAMIC


@pytest.fixture(scope="module")
def md(fx_built, fx_cfg):
    return load_dev_data(fx_cfg, fx_built)


def test_decision_dates_train_and_validation(md, fx_cfg):
    ts, t_end = decision_dates(md, fx_cfg, "train")
    assert ts[0] == pd.Timestamp("2016-01-29")          # no month-end before universe start
    assert t_end == pd.Timestamp("2017-12-29")
    assert t_end not in ts
    tv, tv_end = decision_dates(md, fx_cfg, "validation")
    assert tv[0] == pd.Timestamp("2017-12-29")          # Jan 2018 return decided at Dec 2017
    assert tv_end == pd.Timestamp("2019-12-31")
    assert all(d < fx_cfg.holdout_start for d in tv)


def _corrupt(md, cut, seed=0):
    from src.engine import MarketData
    from src.pit import Panel

    long = md.panel._long.copy()
    after = long["date"] > cut
    rng = np.random.default_rng(seed)
    for c in ("open", "close", "adj_close", "adj_open", "volume"):
        long.loc[after, c] = long.loc[after, c] * rng.uniform(0.5, 1.5, after.sum())
    p = Panel(long, holdout_start=md.panel.holdout_start)
    return MarketData(panel=p, universe=md.universe, status=md.status, days=md.days)


def test_future_corruption_leaves_decisions_at_T_identical(md, fx_cfg):
    ts, t_end = decision_dates(md, fx_cfg, "train")
    T = ts[10]
    a = run_core(md, fx_cfg, ts, t_end)
    b = run_core(_corrupt(md, T), fx_cfg, ts, t_end)
    for key in ("scores", "states"):
        x = a[key][a[key]["date"] <= T].reset_index(drop=True)
        y = b[key][b[key]["date"] <= T].reset_index(drop=True)
        pd.testing.assert_frame_equal(x, y)
    fs_a = a["factor_strength"].loc[:T]
    fs_b = b["factor_strength"].loc[:T]
    pd.testing.assert_frame_equal(fs_a, fs_b)
    investable = ["static", *DYNAMIC]
    ta = a["targets"][(a["targets"]["date"] <= T) & a["targets"]["method"].isin(investable)]
    tb = b["targets"][(b["targets"]["date"] <= T) & b["targets"]["method"].isin(investable)]
    pd.testing.assert_frame_equal(ta.reset_index(drop=True), tb.reset_index(drop=True))
    # and the corruption really changed something after T
    sa = a["scores"][a["scores"]["date"] > T]["mom"].to_numpy()
    sb = b["scores"][b["scores"]["date"] > T]["mom"].to_numpy()
    assert not np.allclose(sa, sb, equal_nan=True)


def test_eligibility_skip_moves_weight_to_other_sleeve(md, fx_cfg):
    cfg = fx_cfg.model_copy(update={"factors": fx_cfg.factors.model_copy(
        update={"low_vol": fx_cfg.factors.low_vol.model_copy(update={"min_obs": 64})})})
    ts, t_end = decision_dates(md, cfg, "train")
    core = run_core(md, cfg, ts, t_end)
    assert core["skipped"]["lv"].all() and not core["skipped"]["mom"].any()
    w = core["w_mom"]
    assert (w[["static", "market_only", "factor_only", "both"]] == 1.0).all().all()
    t0 = core["targets"]
    sub = t0[(t0["method"] == "static") & (t0["date"] == ts[0])]
    mom_ids = set(core["scores"].query("date == @ts[0] and in_mom_sleeve")["id"])
    assert set(sub["id"]) == mom_ids


def test_states_and_rs63_map_to_weights(md, fx_cfg):
    ts, t_end = decision_dates(md, fx_cfg, "validation")
    core = run_core(md, fx_cfg, ts, t_end)
    st = core["states"].set_index("date")
    fs = core["factor_strength"]
    w = core["w_mom"]
    mo = fx_cfg.weights_mom.market_only.model_dump()
    for t in ts:
        assert w.loc[t, "market_only"] == mo.get(st.loc[t, "state"], 0.5)
        r = fs.loc[t, "rs63"]
        exp = 0.5 if not np.isfinite(r) or r == 0 else (0.65 if r > 0 else 0.35)
        assert w.loc[t, "factor_only"] == exp
    assert fs["rs63"].notna().sum() >= len(ts) - 1      # 15-month sleeve buffer before validation
    for m in DYNAMIC:
        assert np.allclose(w[f"static_matched_{m}"], w[m].mean())
    assert set(st["state"]) <= {"up_calm", "up_stress", "down_calm", "down_stress"}
    assert st["episode_id"].is_monotonic_increasing


def test_targets_sum_to_one_and_q5_sleeves(md, fx_cfg):
    ts, t_end = decision_dates(md, fx_cfg, "train")
    core = run_core(md, fx_cfg, ts, t_end)
    sums = core["targets"].groupby(["date", "method"])["weight"].sum()
    assert np.allclose(sums.values, 1.0, atol=1e-9)
    sc = core["scores"]
    q5 = sc[sc["in_mom_sleeve"]]
    assert (q5["mom_q"] == 5).all() and q5["mom_eligible"].all()


@pytest.fixture(scope="module")
def train_run(fx_built, fx_cfg):
    from src.engine import run_backtest

    return run_backtest(fx_cfg, fx_built, "train", log=lambda *_: None)


def test_backtest_writes_outputs_ledger_and_passes_g0(train_run, fx_built):
    d = train_run.run_dir
    for f in ("market_state.parquet", "scores.parquet", "sleeve_nav.parquet", "bench_nav.parquet",
              "factor_strength.parquet", "targets.parquet", "fills.parquet", "portfolio_nav.parquet",
              "monthly_returns.parquet", "metrics.json", "run_manifest.json", "state_table.csv",
              "ic_series.parquet", "quintile_returns.parquet"):
        assert (d / f).exists(), f
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    assert m["g0"]["pass"] is True, m["g0"]
    assert all(m["g0"]["checks"].values())
    led = read_ledger(fx_built.ledger)
    rows = led[led["run_id"] == train_run.run_id]
    assert len(rows) == 7 and set(rows["status"]) == {"valid"}
    assert set(rows["method"]) == set(m["methods"])
    assert (rows["cost_bps"] == 7).all() and (rows["haircut"] == "base").all()
    rm = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
    assert rm["determinism"]["targets"] and rm["outputs"]["metrics.json"]


def test_backtest_is_deterministic(train_run, fx_built, fx_cfg):
    from src.engine import run_backtest

    again = run_backtest(fx_cfg, fx_built, "train", log=lambda *_: None)
    a = json.loads((train_run.run_dir / "run_manifest.json").read_text(encoding="utf-8"))["determinism"]
    b = json.loads((again.run_dir / "run_manifest.json").read_text(encoding="utf-8"))["determinism"]
    assert a == b
    assert again.run_id != train_run.run_id


def test_nav_identity_and_no_holdout_dates_in_outputs(train_run, fx_cfg):
    nav = pd.read_parquet(train_run.run_dir / "portfolio_nav.parquet")
    assert nav["date"].max() < fx_cfg.holdout_start
    assert (nav["nav"] > 0).all()


def test_failed_run_is_ledgered_as_invalid(fx_built, fx_cfg, monkeypatch):
    import src.engine as eng
    from src.execution import AccountingError

    def boom(*a, **k):
        raise AccountingError("planted")

    monkeypatch.setattr(eng, "simulate", boom)
    with pytest.raises(AccountingError):
        eng.run_backtest(fx_cfg, fx_built, "validation", log=lambda *_: None)
    led = read_ledger(fx_built.ledger)
    last = led.iloc[-1]
    assert last["status"] == "invalid" and str(last["g0_pass"]).lower() == "false"
    assert "planted" in str(last["notes"])
