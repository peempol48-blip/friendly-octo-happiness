"""One month, one stock, one method: every number on the path equals the run's own files."""

import shutil

import numpy as np
import pandas as pd
import pytest

from src.app_model import month_path
from src.paths import REPO

QUIET = lambda *_: None  # noqa: E731


@pytest.fixture(scope="module")
def mp(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage
    from src.engine import run_backtest
    from src.paths import Paths
    from tests.fixtures.make_synthetic import make_synthetic

    root = tmp_path_factory.mktemp("monthpath")
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=QUIET)
    build_coverage(fx_cfg, paths)
    tr = run_backtest(fx_cfg, paths, "train", log=QUIET)
    va = run_backtest(fx_cfg, paths, "validation", log=QUIET)
    return paths, tr.run_dir, va.run_dir


def test_backtest_writes_w_mom_and_stock_returns(mp):
    _, _, va = mp
    w = pd.read_parquet(va / "w_mom.parquet")
    assert list(w.columns) == ["date", "method", "w_mom"]
    assert {"static", "market_only", "factor_only", "both"} <= set(w["method"])
    assert (w.loc[w["method"] == "static", "w_mom"].dropna() == 0.5).all()
    sr = pd.read_parquet(va / "stock_returns.parquet")
    assert list(sr.columns) == ["date", "id", "fwd_ret"]
    q = pd.read_parquet(va / "quintile_returns.parquet")
    ew = q[q["factor"] == "mom"].set_index("date")["ew"]
    mean = sr.groupby("date")["fwd_ret"].mean()
    assert np.allclose(mean.reindex(ew.index).to_numpy(), ew.to_numpy(), rtol=0, atol=1e-12)


def test_backfill_reproduces_the_engine_files(mp, fx_cfg, tmp_path):
    from src.engine import load_dev_data
    from src.eval.trace_files import backfill_trace_files

    paths, _, va = mp
    copy = tmp_path / va.name
    shutil.copytree(va, copy)
    (copy / "w_mom.parquet").unlink()
    (copy / "stock_returns.parquet").unlink()
    wrote = backfill_trace_files(copy, load_dev_data(fx_cfg, paths))
    assert sorted(p.name for p in wrote) == ["stock_returns.parquet", "w_mom.parquet"]
    for f in ("w_mom.parquet", "stock_returns.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(copy / f), pd.read_parquet(va / f))
    assert backfill_trace_files(copy, None) == []          # nothing missing, nothing rewritten


def _bought(va, t, col):
    sc = pd.read_parquet(va / "scores.parquet")
    sc = sc[sc["date"] == t]
    return sc[sc[col] & ~sc["hold_lv" if col == "hold_mom" else "hold_mom"]]["id"].iloc[0], sc


def test_month_path_numbers_equal_the_run_files(mp, fx_cfg):
    paths, _, va = mp
    st = pd.read_parquet(va / "market_state.parquet")
    t = st["date"].iloc[3]
    sid, sc = _bought(va, t, "hold_mom")
    p = month_path(paths, va, t, sid, "factor_only", fx_cfg)

    assert p["cutoff"] == t and p["trade_date"] > t
    panel = pd.read_parquet(paths.processed / "panel_dev.parquet", filters=[("id", "==", sid)])
    hist = panel[panel["date"] <= t].sort_values("date")
    assert p["data"]["p_t21"] == hist["adj_close"].iloc[-22] and p["data"]["p_t252"] == hist["adj_close"].iloc[-253]
    row = sc.set_index("id").loc[sid]
    assert p["score"]["mom"] == row["mom"] and p["score"]["mom_q"] == row["mom_q"] and p["score"]["hold_mom"]
    assert "กลุ่ม 5" in p["reason"] and "Momentum" in p["reason"]

    w = pd.read_parquet(va / "w_mom.parquet")
    assert p["w_mom"] == w[(w["date"] == t) & (w["method"] == "factor_only")]["w_mom"].iloc[0]
    tg = pd.read_parquet(va / "targets.parquet")
    assert p["target_weight"] == tg[(tg["date"] == t) & (tg["method"] == "factor_only") & (tg["id"] == sid)]["weight"].iloc[0]
    assert np.isclose(p["target_weight"], p["w_mom"] / p["n_mom"], rtol=0, atol=1e-12)   # Momentum-only name

    fills = pd.read_parquet(va / "fills.parquet")
    nxt = st["date"].iloc[4]
    exp = fills[(fills["method"] == "factor_only") & (fills["id"] == sid) & (fills["date"] > t) & (fills["date"] <= nxt)]
    assert len(p["trades"]) == len(exp) and np.allclose(p["trades"]["notional"], exp["notional"])

    sr = pd.read_parquet(va / "stock_returns.parquet")
    assert p["stock_ret"] == sr[(sr["date"] == t) & (sr["id"] == sid)]["fwd_ret"].iloc[0]
    mr = pd.read_parquet(va / "monthly_returns.parquet")
    exp_m = mr[(mr["date"] == nxt) & (mr["method"] == "factor_only") & (mr["cost_bps"] == 7.0) & (mr["haircut"] == "base")]
    assert p["month_end"] == nxt and p["method_ret"] == exp_m["ret"].iloc[0]


def test_month_path_explains_a_stock_that_was_not_bought(mp, fx_cfg):
    paths, _, va = mp
    t = pd.read_parquet(va / "market_state.parquet")["date"].iloc[2]
    sc = pd.read_parquet(va / "scores.parquet")
    sc = sc[(sc["date"] == t) & sc["mom_eligible"] & sc["lv_eligible"] & ~sc["hold_mom"] & ~sc["hold_lv"]]
    sid = sc["id"].iloc[0]
    p = month_path(paths, va, t, sid, "static", fx_cfg)
    assert p["target_weight"] == 0.0 and len(p["trades"]) == 0 or p["trades"]["side"].eq("sell").all()
    assert "ไม่ถูกซื้อ" in p["reason"]


def test_app_shows_the_path(mp, monkeypatch):
    from streamlit.testing.v1 import AppTest

    paths, _, _ = mp
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    monkeypatch.setenv("FACTOR_LAB_APP_SOURCE", "fixture")
    at = AppTest.from_file(str(REPO / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    for step in ("1 · ข้อมูลที่ใช้", "2 · คะแนน", "3 · เหตุผล", "4 · น้ำหนักเป้าหมาย", "5 · รายการซื้อขาย",
                 "6 · ผลเดือนถัดไป", "ผลทั้งช่วงตอบคำถามวิจัยได้แค่ไหน"):
        assert step in text, step
    opts = at.segmented_control(key="path_method").options
    assert any("factor_only" in o for o in opts) and len(opts) == 4
