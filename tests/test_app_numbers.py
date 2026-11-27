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
