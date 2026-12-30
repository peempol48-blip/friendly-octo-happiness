"""Per-year breakdown: written with every backtest, backfilled by `breakdown`, shown in the app unchanged."""

import math
import re

import numpy as np
import pandas as pd
import pytest

from src.app_model import by_year_table
from src.app_text import column_spec
from src.eval.by_year import BY_YEAR_COLS, yearly_table
from src.paths import REPO

THAI = re.compile(r"[฀-๿]")


@pytest.fixture(scope="module")
def yroot(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage
    from src.engine import run_backtest
    from src.paths import Paths
    from tests.fixtures.make_synthetic import make_synthetic

    q = lambda *_: None  # noqa: E731
    root = tmp_path_factory.mktemp("byyear")
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=q)
    build_coverage(fx_cfg, paths)
    tr = run_backtest(fx_cfg, paths, "train", log=q)
    va = run_backtest(fx_cfg, paths, "validation", log=q)
    return paths, tr.run_dir, va.run_dir


def _holding_year(d) -> int:
    d = pd.Timestamp(d)
    return d.year + 1 if d.month == 12 else d.year


def test_backtest_writes_by_year_and_it_matches_the_monthly_files(yroot):
    _, tr, _ = yroot
    by = pd.read_csv(tr / "by_year.csv")
    assert list(by.columns) == BY_YEAR_COLS
    ic = pd.read_parquet(tr / "ic_series.parquet")
    qr = pd.read_parquet(tr / "quintile_returns.parquet")
    mom_ic = ic[ic["factor"] == "mom"]
    assert by["yr_months"].sum() == len(mom_ic)
    qm = qr[qr["factor"] == "mom"]
    assert by["yr_down"].sum() == int((qm["trend"] == "down").sum())
    for _, row in by.iterrows():
        y = int(row["year"])
        sel = mom_ic[[_holding_year(d) == y for d in mom_ic["date"]]]
        assert math.isclose(row["yr_mom_ic"], sel["ic"].mean(), rel_tol=0, abs_tol=1e-12)
        lv = qr[(qr["factor"] == "lv") & np.array([_holding_year(d) == y for d in qr["date"]])]
        assert math.isclose(row["yr_lv_q5q1"], lv["q5_q1"].mean(), rel_tol=0, abs_tol=1e-12)


def test_yearly_table_counts_the_holding_month_year():
    dates = pd.to_datetime(["2016-11-30", "2016-12-30", "2017-01-31"])
    ic = pd.DataFrame({"date": list(dates) * 2, "factor": ["mom"] * 3 + ["lv"] * 3, "ic": [0.1, 0.2, 0.3, 1, 2, 3],
                       "n": 50})
    qr = pd.DataFrame({"date": list(dates) * 2, "factor": ["mom"] * 3 + ["lv"] * 3,
                       "q5_q1": [0.01, 0.02, 0.03, 0.1, 0.2, 0.3], "ew": [0.5, 0.6, 0.7] * 2,
                       "state": ["up_calm", "down_stress", "up_stress"] * 2, "trend": ["up", "down", "up"] * 2})
    t = yearly_table(qr, ic).set_index("year")
    assert t.loc[2016, "yr_months"] == 1 and t.loc[2017, "yr_months"] == 2   # Dec 30 decides January's holding
    assert t.loc[2017, "yr_down"] == 1 and t.loc[2017, "yr_stress"] == 2
    assert math.isclose(t.loc[2017, "yr_mom_ic"], 0.25) and math.isclose(t.loc[2017, "yr_ew"], 0.65)


def test_breakdown_backfills_existing_runs(yroot, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    paths, tr, va = yroot
    before = (va / "by_year.csv").read_bytes()
    (va / "by_year.csv").unlink()
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    r = CliRunner().invoke(app, ["breakdown", "--fixture"])
    assert r.exit_code == 0, r.output
    assert (va / "by_year.csv").read_bytes() == before


def test_breakdown_does_not_fill_an_old_run_with_prices_from_rebuilt_data(yroot, monkeypatch, tmp_path):
    import json
    import shutil
    from dataclasses import replace

    from typer.testing import CliRunner

    from run_lab import app

    paths, _, va = yroot
    root = tmp_path / "copy"
    shutil.copytree(paths.root, root)
    d = replace(paths, root=root).runs / va.name
    want = (d / "w_mom.parquet").read_bytes()
    (d / "w_mom.parquet").unlink()
    (d / "stock_returns.parquet").unlink()
    man = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
    (d / "run_manifest.json").write_text(json.dumps({**man, "data_hash": "older data"}), encoding="utf-8")
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(root))
    r = CliRunner().invoke(app, ["breakdown", "--fixture"])
    assert r.exit_code == 0, r.output
    assert (d / "w_mom.parquet").read_bytes() == want            # made from the run's own files
    assert not (d / "stock_returns.parquet").exists()            # would need the prices the run was made on
    assert va.name in r.output and "other data" in r.output


def test_app_table_cells_equal_the_files_and_have_thai_help(yroot):
    _, tr, va = yroot
    tb = by_year_table(tr, va)
    assert tb is not None and set(tb.df["period"]) == {"train", "validation"}
    files = {"train": pd.read_csv(tr / "by_year.csv"), "validation": pd.read_csv(va / "by_year.csv")}
    checked = 0
    for i in range(len(tb.df)):
        for c in tb.df.columns:
            ref = tb.paths.iloc[i][c]
            if ref:
                period, rest = ref.split("/by_year.csv@")
                year, col = rest.split("#")
                f = files[period]
                v = f.loc[f["year"] == int(year), col].iloc[0]
                a = tb.df.iloc[i][c]
                assert (pd.isna(a) and pd.isna(v)) or float(a) == float(v), (i, c)
                checked += 1
    assert checked > 10
    for c in tb.df.columns:
        label, kind, help_text = column_spec(c)
        assert label and THAI.search(help_text), c
        assert kind in ("pct", "num2", "num3", "int", "bps", "text", "bool"), c


def test_app_renders_the_by_year_table(yroot, monkeypatch):
    from streamlit.testing.v1 import AppTest

    paths, tr, va = yroot
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    monkeypatch.setenv("FACTOR_LAB_APP_SOURCE", "fixture")
    at = AppTest.from_file(str(REPO / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    tb = by_year_table(tr, va)
    hit = False
    for df in (d.value for d in at.dataframe):
        if list(df.columns) == list(tb.df.columns) and len(df) == len(tb.df):
            num = [c for c in df.columns if pd.api.types.is_numeric_dtype(tb.df[c])]
            hit = all(np.allclose(df.reset_index(drop=True)[c].astype(float), tb.df[c].astype(float), rtol=0, atol=0,
                                  equal_nan=True) for c in num)
            if hit:
                break
    assert hit, "by-year table not rendered with identical numbers"
