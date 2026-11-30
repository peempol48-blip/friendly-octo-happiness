"""E7.4 diagnostics added after the baseline results were seen, and E6.3 reporting. Never gated.

Everything here is written with `post_hoc: true` and shown with the label "added after the result was seen"
(prereg Addendum E7.4). Gates G0-G5 and their verdicts never read these numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from src.eval.robust import dsr_for_series
from src.ledger import read_ledger
from src.manifest import write_json
from src.weights import DYNAMIC

LABEL_EN = "added after the result was seen (diagnostic, never a gate)"
LABEL_TH = "คิดเพิ่มหลังเห็นผล (ตัวเลขประกอบ ไม่ใช่เกณฑ์)"
DISTINCT_KEYS = ["config_hash", "experiment_type", "params_json", "method"]


def psr_active(a, b) -> float:
    """Probabilistic Sharpe ratio (no deflation) of the paired difference a - b of two monthly series."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(dsr_for_series(a[ok] - b[ok], 1, float("nan"))["dsr"])


def required_sharpe(t: int, g3: float, g4: float, sr_star: float, target: float = 0.95) -> float:
    """The monthly Sharpe at which the DSR formula equals `target`, for a series with these T, skew and
    kurtosis and this SR*. NaN when no root exists in (SR*, SR* + 3)."""
    def f(sr: float) -> float:
        denom = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
        if denom <= 0:
            return 1.0
        return float(norm.cdf((sr - sr_star) * np.sqrt(t - 1) / np.sqrt(denom))) - target

    lo, hi = float(sr_star), float(sr_star) + 3.0
    if t < 2 or not (f(lo) < 0 < f(hi)):
        return float("nan")
    return float(brentq(f, lo, hi, xtol=1e-12))


def trial_counts(ledger: pd.DataFrame, period: str) -> dict:
    """N as §2.8 counts it (rows in the period) next to the number of distinct trials."""
    sub = ledger[ledger["period"] == period]
    keys = [k for k in DISTINCT_KEYS if k in sub.columns]
    return {"n_trials_raw": int(len(sub)),
            "n_trials_distinct": int(len(sub.fillna("").astype({k: str for k in keys}).drop_duplicates(keys)))}


def min_detectable_ic(ic) -> float:
    """Mean IC needed for t about 2: 2 * std(monthly IC) / sqrt(months) (E6.3)."""
    ic = pd.Series(ic, dtype=float).dropna()
    if len(ic) < 2:
        return float("nan")
    return float(2 * ic.std(ddof=1) / np.sqrt(len(ic)))


def _base_series(run_dir: Path, cfg) -> dict:
    mr = pd.read_parquet(Path(run_dir) / "monthly_returns.parquet")
    mr = mr[(mr["cost_bps"] == float(cfg.costs_bps.base)) & (mr["haircut"] == "base")]
    return {m: g.sort_values("date")["excess"].to_numpy(float) for m, g in mr.groupby("method")}


def _period_block(cfg, paths, run: dict, period: str, ledger: pd.DataFrame) -> dict:
    m = json.loads((Path(run["dir"]) / "metrics.json").read_text(encoding="utf-8"))
    x = _base_series(run["dir"], cfg)
    d = m["methods"]["static"]["dsr"]
    fam = ledger[(ledger["period"] == period) & (ledger["experiment_type"] == "baseline")]
    fam_sr = pd.to_numeric(fam["net_sharpe_m"], errors="coerce").dropna()
    fam_var = float(fam_sr.var(ddof=1)) if len(fam_sr) >= 2 else float("nan")
    ic = pd.read_parquet(Path(run["dir"]) / "ic_series.parquet")
    return {
        "psr_active_vs_static": {k: psr_active(x[k], x["static"]) for k in DYNAMIC if k in x and "static" in x},
        "static_sharpe_m": float(d["sr"]),
        "required_sharpe_m_for_dsr": required_sharpe(int(d["t"]), float(d["skew"]), float(d["kurtosis"]),
                                                     float(d["sr_star"]), float(cfg.gates.dsr_min)),
        "ew_sharpe_m": m["benchmarks"]["ew"]["gross"]["sharpe_m"],
        **trial_counts(ledger, period),
        "min_detectable_ic": {f: min_detectable_ic(ic.loc[ic["factor"] == f, "ic"]) for f in ("mom", "lv")},
        "ic_mean": {f: m["factors"][f]["ic"]["mean"] for f in ("mom", "lv")},
        "dsr_by_family": {"family": "baseline", "n_trials": int(len(fam)),
                          "dsr": {k: dsr_for_series(x[k], max(int(len(fam)), 1), fam_var)["dsr"]
                                  for k in ("static", *DYNAMIC) if k in x}},
    }


def posthoc(cfg, paths, tr: dict, va: dict) -> dict:
    """Write <validation run>/diagnostics_posthoc.json for a baseline pair and return it."""
    from src.eval.metrics import clean

    ledger = read_ledger(paths.ledger)
    out = {
        "post_hoc": True, "label": LABEL_EN, "label_th": LABEL_TH,
        "train_run_id": tr["run_id"], "validation_run_id": va["run_id"],
        "note": "Gates G0-G5 do not read this file. The DSR leg of G3b tests the method's own Sharpe, not its "
                "difference from static; psr_active_vs_static is that difference's probabilistic Sharpe ratio.",
        "periods": {"train": _period_block(cfg, paths, tr, "train", ledger),
                    "validation": _period_block(cfg, paths, va, "validation", ledger)},
    }
    out = clean(out)
    write_json(Path(va["dir"]) / "diagnostics_posthoc.json", out)
    return out
