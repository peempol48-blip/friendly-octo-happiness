"""S3 market state at close T (CLAUDE.md §2.5), read through a PITView."""

from __future__ import annotations

import numpy as np
import pandas as pd


def stress_percentile(v: pd.Series, lookback: int) -> float:
    """Percentile (0-100, weak) of the last value among the `lookback` values BEFORE it (T excluded)."""
    v = pd.Series(v).astype(float)
    if len(v) < lookback + 1:
        return float("nan")
    window = v.iloc[-1 - lookback:-1]
    x = v.iloc[-1]
    if window.isna().any() or np.isnan(x):
        return float("nan")
    return float(100.0 * (window <= x).mean())


def market_state_at(view, cfg) -> dict:
    ms = cfg.market_state
    need = ms.stress_lookback + ms.vol_window + 2
    g = view.get("close", ids=["^GSPC"])["^GSPC"].dropna().iloc[-max(need, ms.trend_sma):]
    out = {"date": view.as_of, "close": float(g.iloc[-1]) if len(g) else np.nan}
    out["sma200"] = float(g.iloc[-ms.trend_sma:].mean()) if len(g) >= ms.trend_sma else np.nan
    lr = np.log(g).diff()
    vol = lr.rolling(ms.vol_window).std(ddof=1) * np.sqrt(252)
    out["vol21"] = float(vol.iloc[-1]) if len(vol) else np.nan
    out["vol_pct"] = stress_percentile(vol, ms.stress_lookback)
    if np.isnan(out["sma200"]) or np.isnan(out["vol_pct"]):
        out.update(trend="undefined", stress=False, state="undefined")
        return out
    out["trend"] = "up" if out["close"] > out["sma200"] else "down"
    out["stress"] = bool(out["vol_pct"] >= ms.stress_pct)
    out["state"] = f"{out['trend']}_{'stress' if out['stress'] else 'calm'}"
    return out


def episode_ids(states: pd.Series) -> pd.Series:
    s = pd.Series(states).reset_index(drop=True)
    return (s != s.shift(1)).cumsum().astype(int)
