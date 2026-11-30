"""E5 app tab: every displayed mining number equals its source file, columns have Thai help, the tab renders."""

import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from src.app_model import MINING_TAB, mining_view
from src.app_text import column_spec
from src.paths import REPO

THAI = re.compile(r"[฀-๿]")
HALF = {"ic_half1": ("ic_halves", 0), "ic_half2": ("ic_halves", 1), "q5q1_half1": ("q5q1_halves", 0),
        "q5q1_half2": ("q5q1_halves", 1)}


@pytest.fixture(scope="module")
def mine_app(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage
    from src.engine import run_backtest
    from src.mining.alphalens_report import export_alphalens
    from src.mining.confirm import confirm
    from src.mining.dsl import parse
    from src.mining.miner import run_mining
    from src.mining.pipeline import evaluate_expressions, prepare
    from src.paths import Paths
    from tests.fixtures.make_synthetic import PLANTED, make_synthetic

    q = lambda *_: None  # noqa: E731
    root = tmp_path_factory.mktemp("appmine")
    make_synthetic(root, seed=fx_cfg.seed, planted="reversal")
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=q)
    build_coverage(fx_cfg, paths)
    run_backtest(fx_cfg, paths, "train", log=q)
    run_backtest(fx_cfg, paths, "validation", log=q)
    evaluate_expressions(fx_cfg, paths, [{"expr": PLANTED["reversal"]}], actor="human", log=q)
    from src.mining.placebo import g5p_for_passers

    g5p_for_passers(fx_cfg, paths, prepare(fx_cfg, paths, log=q), log=q)   # a shortlist needs G5 and G5p (E6.2)
    confirm(fx_cfg, paths, log=q)   # before the mock run: its extra trials raise the DSR bar for the passer
    run_mining(fx_cfg, paths, {}, provider="mock", log=q, load_env=False)
    node = parse(PLANTED["reversal"])
    from src.mining.dsl import ast_hash

    export_alphalens(prepare(fx_cfg, paths, log=q), node, paths.runs / "mining_reports" / ast_hash(node))
    return paths


def _resolve(runs, ref: str):
    src, col = ref.split("#")
    if "@" in src:
        f, key = src.split("@")
    else:
        f, key = src, None
    p = runs / f
    if p.suffix == ".csv":
        df = pd.read_csv(p)
        return df.loc[df["idx"] == int(key), col].iloc[0]
    obj = json.loads(p.read_text(encoding="utf-8"))
    if key:
        for part in key.split("."):
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    if col in HALF:
        name, k = HALF[col]
        return obj[name][k]
    return obj.get(col)   # a key the file does not have (e.g. rounds_done of a `mine eval` session) shows empty


def _same(a, b) -> bool:
    if b is None or (isinstance(b, float) and math.isnan(b)):
        return a is None or (isinstance(a, float) and math.isnan(a))
    return float(a) == float(b)


def test_every_mining_cell_equals_its_source_file(mine_app, fx_cfg):
    mv = mining_view(mine_app, fx_cfg.data.snapshot_id)
    assert mv.candidates is not None and mv.confirmations is not None and mv.sessions is not None
    assert mv.n_passed >= 1 and mv.mock_sessions and mv.choices and mv.report_dirs
    checked = 0
    for tb in (mv.candidates, mv.confirmations, mv.sessions):
        for i in range(len(tb.df)):
            for c in tb.df.columns:
                ref = tb.paths.iloc[i][c]
                if ref:
                    assert _same(tb.df.iloc[i][c], _resolve(mine_app.runs, ref)), (tb.key, i, c, ref)
                    checked += 1
    assert checked > 50


def test_every_mining_column_has_thai_label_help_and_format(mine_app, fx_cfg):
    mv = mining_view(mine_app, fx_cfg.data.snapshot_id)
    for tb in (mv.candidates, mv.confirmations, mv.sessions):
        for c in tb.df.columns:
            label, kind, help_text = column_spec(c)
            assert label and THAI.search(help_text), (c, help_text)
            assert kind in ("pct", "num2", "num3", "int", "bps", "text", "bool"), (c, kind)


def test_app_renders_the_mining_tab(mine_app, fx_cfg, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(mine_app.root))
    monkeypatch.setenv("FACTOR_LAB_APP_SOURCE", "fixture")
    at = AppTest.from_file(str(REPO / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert MINING_TAB in [t.label for t in at.tabs]
    mv = mining_view(mine_app, fx_cfg.data.snapshot_id)
    rendered = [d.value for d in at.dataframe]
    for tb in (mv.candidates, mv.confirmations, mv.sessions):
        hit = False
        for df in rendered:
            if list(df.columns) == list(tb.df.columns) and len(df) == len(tb.df):
                a = df.reset_index(drop=True)
                num = [c for c in a.columns if pd.api.types.is_numeric_dtype(tb.df[c])]
                if all(np.allclose(a[c].astype(float), tb.df[c].astype(float), rtol=0, atol=0, equal_nan=True)
                       for c in num):
                    hit = True
        assert hit, f"{tb.key} not rendered with identical numbers"
    assert any("MOCK MINER" in e.value for e in at.error)
    assert any("ผ่าน G5" in m.value for m in at.markdown)
