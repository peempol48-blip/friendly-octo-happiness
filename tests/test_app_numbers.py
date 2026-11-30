"""app_numbers (CLAUDE.md §13.2, §15): every metrics-derived number displayed equals metrics.json,
and the app starts with no .env and no network."""

import math

import numpy as np
import pandas as pd
import pytest

from src.app_model import BANNER_HANDTRACE, agent_table, factor_tables, lookup, method_tables
from src.paths import REPO


@pytest.fixture(scope="module")
def app_root(tmp_path_factory, fx_cfg):
    from src.agent.runner import run_agent_demo
    from src.data.build_panel import build
    from src.data.coverage import build_coverage
    from src.engine import run_backtest
    from src.paths import Paths
    from tests.fixtures.make_synthetic import make_synthetic

    root = tmp_path_factory.mktemp("app")
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=lambda *_: None)
    build_coverage(fx_cfg, paths)
    tr = run_backtest(fx_cfg, paths, "train", log=lambda *_: None)
    va = run_backtest(fx_cfg, paths, "validation", log=lambda *_: None)
    ag = run_agent_demo(fx_cfg, paths, checks={"agent_real_allowed": False}, log=lambda *_: None)
    return root, tr, va, ag


def _same(a, b) -> bool:
    if b is None:
        return a is None or (isinstance(a, float) and math.isnan(a))
    return float(a) == float(b)


def _check_table(tb, m):
    assert tb.df.shape == tb.paths.shape
    n = 0
    for i in range(len(tb.df)):
        for c in tb.df.columns:
            path = tb.paths.at[i, c]
            if path:
                assert _same(tb.df.at[i, c], lookup(m, path)), (tb.key, i, c, path)
                n += 1
    return n


def test_every_table_cell_equals_metrics_json(app_root):
    from src.runs import load_metrics

    _, tr, va, ag = app_root
    for run in (tr, va):
        m = load_metrics(run.run_dir)
        total = sum(_check_table(tb, m) for tb in factor_tables(m) + method_tables(m))
        assert total > 100
    variant, parent = load_metrics(ag.run_dir), load_metrics(va.run_dir)
    assert _check_table(agent_table(variant, parent), {"variant": variant, "parent": parent}) == 12


def test_app_renders_exactly_the_model_tables_without_env(app_root, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from src.runs import load_metrics

    root, tr, va, ag = app_root
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(root))
    monkeypatch.setenv("FACTOR_LAB_APP_SOURCE", "fixture")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file(str(REPO / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    rendered = [d.value for d in at.dataframe]
    m = load_metrics(va.run_dir)
    expected = factor_tables(m) + method_tables(m) + [agent_table(load_metrics(ag.run_dir), m)]
    for tb in expected:
        hit = False
        for df in rendered:
            if list(df.columns) == list(tb.df.columns) and len(df) == len(tb.df):
                a = df.reset_index(drop=True)
                num = [c for c in a.columns if pd.api.types.is_numeric_dtype(tb.df[c])]
                if all(np.allclose(a[c].astype(float), tb.df[c].astype(float), rtol=0, atol=0, equal_nan=True)
                       for c in num):
                    hit = True
                    break
        assert hit, f"table {tb.key} not rendered with identical numbers"
    texts = " ".join(x.value for x in at.warning) + " " + " ".join(x.value for x in at.error)
    assert BANNER_HANDTRACE in texts
    assert "MOCK AGENT" in texts
    assert any("FIXTURE" in x.value for x in at.info)


# ----------------------------------------------------------------------------- newcomer app: headline numbers
def test_headline_cells_equal_metrics_json(app_root):
    import re

    from src.app_model import PLAIN_METHOD, column_spec, headline_table
    from src.runs import load_metrics

    _, tr, va, _ = app_root
    for run in (tr, va):
        m = load_metrics(run.run_dir)
        tb = headline_table(m)
        assert list(tb.df.columns) == ["portfolio", "CAGR", "max drawdown", "Sharpe (ann.)", "basis"]
        assert tb.df["portfolio"].iloc[0] == PLAIN_METHOD["static"]
        assert _check_table(tb, m) == 12
        for c in tb.df.columns:
            label, _, help_text = column_spec(c)
            assert label and re.search(r"[฀-๿]", help_text), c


def test_headline_skips_missing_method(app_root):
    import copy

    from src.app_model import PLAIN_METHOD, headline_table
    from src.runs import load_metrics

    _, _, va, _ = app_root
    m = copy.deepcopy(load_metrics(va.run_dir))
    del m["methods"]["market_only"]
    tb = headline_table(m)
    assert len(tb.df) == 3
    assert tb.df["portfolio"].iloc[0] == PLAIN_METHOD["static"]
    assert PLAIN_METHOD["market_only"] not in tb.df["portfolio"].tolist()
    assert _check_table(tb, m) == 9


def test_bought_members_treats_nan_as_not_bought():
    from src.app_model import BOUGHT_COLUMNS, bought_members

    nan = float("nan")
    members = pd.DataFrame({
        "id": ["A", "B", "C", "D"], "priced": [True, False, True, True],
        "mom": [0.3, nan, 0.1, 0.2], "mom_pct": [95.0, nan, 40.0, 50.0], "in_mom_sleeve": [True, nan, False, nan],
        "lv": [-0.01, nan, -0.005, -0.02], "lv_pct": [30.0, nan, 90.0, 10.0], "in_lv_sleeve": [nan, nan, True, False]})
    out = bought_members(members)
    assert out["id"].tolist() == ["A", "C"]
    assert list(out.columns) == BOUGHT_COLUMNS
    assert out["in_mom_sleeve"].dtype == bool and out["in_lv_sleeve"].dtype == bool
    assert out["in_mom_sleeve"].tolist() == [True, False]
    assert out["in_lv_sleeve"].tolist() == [False, True]


# ----------------------------------------------------------------------------- newcomer app: home tab
HOME_TABS = ["เริ่มที่นี่", "ดูทีละเดือน", "กฎเลือกหุ้นได้ผลไหม", "ปรับตามตลาดช่วยไหม", "AI ลองเปลี่ยนกฎ"]


def _run_app(root, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(root))
    monkeypatch.setenv("FACTOR_LAB_APP_SOURCE", "fixture")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file(str(REPO / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_home_tab_answers_first(app_root, monkeypatch, fx_cfg):
    import json

    from src.app_model import MINING_TAB, fmt_value, headline_table, verdicts
    from src.app_text import RESEARCH_TAB
    from src.runs import load_metrics

    root, tr, va, ag = app_root
    at = _run_app(root, monkeypatch)
    assert [t.label for t in at.tabs] == [*HOME_TABS, MINING_TAB, RESEARCH_TAB, "คำศัพท์"]   # E7 added one tab
    train, validation, variant = load_metrics(tr.run_dir), load_metrics(va.run_dir), load_metrics(ag.run_dir)
    gp = va.run_dir / "gates.json"
    gates = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else None
    g4 = json.loads((ag.run_dir / "g4.json").read_text(encoding="utf-8"))
    shown = " ".join(x.value for x in at.markdown)
    for v in verdicts(train, validation, gates, g4, fx_cfg, variant=variant):
        assert v["plain_q"] in shown and v["plain_a"] in shown, v["key"]
    metric_values = [x.value for x in at.metric]
    for _, row in headline_table(validation).df.iterrows():
        assert fmt_value("pct", row["CAGR"]) in metric_values, row["portfolio"]
    va_years = f"{fx_cfg.periods.validation[0].year}–{fx_cfg.periods.validation[1].year}"
    assert any(va_years in o for o in at.sidebar.radio[0].options)
    assert BANNER_HANDTRACE in " ".join(x.value for x in at.warning)


def test_detail_tables_are_folded_under_expert_expanders(app_root, monkeypatch):
    from src.app_model import BOUGHT_COLUMNS

    root = app_root[0]
    at = _run_app(root, monkeypatch)
    detail = [e for e in at.expander if e.label == "ดูตัวเลขละเอียด (สำหรับผู้เชี่ยวชาญ)"]
    assert len(detail) >= 4
    assert any(list(d.value.columns) == BOUGHT_COLUMNS for d in at.dataframe)
