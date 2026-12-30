"""Real-data check of the month path with the AAPL example (T = 2010-12-31, first validation decision).

Raw values are the same in every real baseline validation run with the trace files (same snapshot, same §2 rules).
Percentiles, quintiles, weights and RS63 depend on which names are priced, so they are pinned per version of the data:
ORIGINAL are the values quoted to the human from run 20261127T154215_validation; CORRECTED were computed on
2026-12-28 straight from the corrected prices, without this project's formulas (4 fewer ranked names: 328 -> 324).
A run on data with no entry here is skipped by name: compute its values independently and add them.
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


ORIGINAL = {"mom_pct": 91.1585, "lv_pct": 60.6707, "lv_q": 4, "jnj_lv_pct": 99.0854, "n_q5": 65, "rs63": 0.0595}
CORRECTED = {"mom_pct": 91.3580, "lv_pct": 60.1852, "lv_q": 3, "jnj_lv_pct": 99.0741, "n_q5": 64, "rs63": 0.0804}
# Independently ranked 342 eligible members at the first decision after 25 ticker mappings.
# RS63 cross-checked using both daily sleeve NAVs 63 sessions apart.
REMAPPED = {"mom_pct": 91.2281, "lv_pct": 59.9415, "lv_q": 3, "jnj_lv_pct": 99.1228, "n_q5": 68, "rs63": 0.0773}
# Recomputed from the latest panel at 2010-12-31: unchanged ranks and sleeve RS63 = 0.07729978.
EXPECTED = {"bf26bb209f4e1ab04b359db65bd896712b77d4c12782047bbb0109597b553c06": REMAPPED,
            "74c305ee52faa8d64d91130b47e250e5caba8fce6fd2ebd8863fa74feb6ddb11": REMAPPED,
            None: ORIGINAL,       # runs made before the data hash was recorded
            "be2b893c55d617260b29019e82b392517f43431063b7d6fe2f85387d90cfb2b5": CORRECTED}


def _expected(run_dir) -> dict:
    key = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")).get("data_hash")
    if key not in EXPECTED:
        pytest.skip(f"{run_dir.name}: no independently computed values for data {key[:12]}")
    return EXPECTED[key]


RUNS = _runs()
pytestmark = pytest.mark.skipif(not RUNS, reason="no real validation run with trace files on this machine")


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO / "config" / "experiment.yaml")


def _close(a, b, tol):
    assert a is not None and abs(a - b) <= tol, (a, b)


@pytest.mark.parametrize("run_dir", RUNS, ids=[d.name for d in RUNS])
def test_aapl_path_matches_the_example(run_dir, cfg):
    e = _expected(run_dir)
    p = month_path(REAL, run_dir, T, "AAPL", "factor_only", cfg)
    assert p["cutoff"] == T and p["trade_date"] == pd.Timestamp("2011-01-03")
    assert p["month_end"] == pd.Timestamp("2011-01-31")
    s = p["score"]
    _close(s["mom"], 0.5014, 5e-5)
    _close(s["mom_pct"], e["mom_pct"], 5e-5)
    assert s["mom_q"] == 5 and bool(s["hold_mom"])
    _close(s["lv"], -0.0124, 5e-5)
    _close(s["lv_pct"], e["lv_pct"], 5e-5)
    assert s["lv_q"] == e["lv_q"] and not bool(s["hold_lv"])
    assert p["state"] == "up_calm"
    _close(p["close"], 1257.64, 5e-3)
    _close(p["sma200"], 1146.2397, 5e-5)
    _close(p["rs63"], e["rs63"], 5e-5)
    assert p["n_mom"] == e["n_q5"] and p["n_lv"] == e["n_q5"]
    assert p["w_mom"] == 0.65
    _close(p["target_weight"], 0.65 / e["n_q5"], 1e-12)
    assert "กลุ่ม 5" in p["reason"] and "ซื้อเข้าพอร์ต Momentum" in p["reason"]
    buy = p["trades"][p["trades"]["date"] == pd.Timestamp("2011-01-03")]
    assert len(buy) == 1 and buy["side"].iloc[0] == "buy"
    _close(float(buy["notional"].iloc[0]), 0.65 / e["n_q5"], 1e-4)


@pytest.mark.parametrize("run_dir", RUNS, ids=[d.name for d in RUNS])
def test_weights_of_every_method_and_jnj(run_dir, cfg):
    e = _expected(run_dir)
    for m, w in {"static": 0.50, "market_only": 0.50, "factor_only": 0.65, "both": 0.575}.items():
        _close(month_path(REAL, run_dir, T, "AAPL", m, cfg)["target_weight"], w / e["n_q5"], 1e-12)
    j = month_path(REAL, run_dir, T, "JNJ", "factor_only", cfg)
    _close(j["score"]["lv_pct"], e["jnj_lv_pct"], 5e-5)
    assert bool(j["score"]["hold_lv"]) and not bool(j["score"]["hold_mom"])
    _close(j["target_weight"], 0.35 / e["n_q5"], 1e-12)
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m["period"] == "validation"
