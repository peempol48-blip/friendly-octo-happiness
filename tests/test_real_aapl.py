"""Real-data check of the month path with the AAPL example (T = 2010-12-31, first validation decision).

Expected values are the ones quoted to the human from validation run 20261127T154215_validation. Every real
baseline validation run with the trace files must show the same numbers (same snapshot, same §2 rules).
Skipped where the real runs are not on disk (CI, fresh clones).
"""

import json

import pandas as pd
import pytest

from src.app_model import month_path
from src.config import load_config
from src.paths import REPO, Paths

REAL = Paths(repo=REPO, root=REPO, fixture=False)
T = pd.Timestamp("2010-12-31")


def _runs():
    out = []
    for d in sorted(REAL.runs.glob("*_validation")):
        if (d / "proposal.json").exists() or not (d / "w_mom.parquet").exists():
            continue
        st = pd.read_parquet(d / "market_state.parquet")
        if (st["date"] == T).any():
            out.append(d)
    return out


RUNS = _runs()
pytestmark = pytest.mark.skipif(not RUNS, reason="no real validation run with trace files on this machine")


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO / "config" / "experiment.yaml")


def _close(a, b, tol):
    assert a is not None and abs(a - b) <= tol, (a, b)


@pytest.mark.parametrize("run_dir", RUNS, ids=[d.name for d in RUNS])
def test_aapl_path_matches_the_example(run_dir, cfg):
    p = month_path(REAL, run_dir, T, "AAPL", "factor_only", cfg)
    assert p["cutoff"] == T and p["trade_date"] == pd.Timestamp("2011-01-03")
    assert p["month_end"] == pd.Timestamp("2011-01-31")
    s = p["score"]
    _close(s["mom"], 0.5014, 5e-5)
    _close(s["mom_pct"], 91.1585, 5e-5)
    assert s["mom_q"] == 5 and bool(s["hold_mom"])
    _close(s["lv"], -0.0124, 5e-5)
    _close(s["lv_pct"], 60.6707, 5e-5)
    assert s["lv_q"] == 4 and not bool(s["hold_lv"])
    assert p["state"] == "up_calm"
    _close(p["close"], 1257.64, 5e-3)
    _close(p["sma200"], 1146.2397, 5e-5)
    _close(p["rs63"], 0.0595, 5e-5)
    assert p["n_mom"] == 65 and p["n_lv"] == 65
    assert p["w_mom"] == 0.65
    _close(p["target_weight"], 0.65 / 65, 1e-12)
    assert "กลุ่ม 5" in p["reason"] and "ซื้อเข้าพอร์ต Momentum" in p["reason"]
    buy = p["trades"][p["trades"]["date"] == pd.Timestamp("2011-01-03")]
    assert len(buy) == 1 and buy["side"].iloc[0] == "buy"
    _close(float(buy["notional"].iloc[0]), 0.01, 1e-4)


@pytest.mark.parametrize("run_dir", RUNS, ids=[d.name for d in RUNS])
def test_weights_of_every_method_and_jnj(run_dir, cfg):
    exp = {"static": 0.00769, "market_only": 0.00769, "factor_only": 0.01, "both": 0.00885}
    for m, w in exp.items():
        _close(month_path(REAL, run_dir, T, "AAPL", m, cfg)["target_weight"], w, 5e-6)
    j = month_path(REAL, run_dir, T, "JNJ", "factor_only", cfg)
    _close(j["score"]["lv_pct"], 99.0854, 5e-5)
    assert bool(j["score"]["hold_lv"]) and not bool(j["score"]["hold_mom"])
    _close(j["target_weight"], 0.00538, 5e-6)
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m["period"] == "validation"
