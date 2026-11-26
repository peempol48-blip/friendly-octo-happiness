"""S6 Momentum sleeve weight per method (CLAUDE.md §2.6). Low Vol gets 1 - w_MOM.

static_matched_<m> is an attribution benchmark, NOT an investable strategy: it uses the
full-period average of method m's w_MOM.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DYNAMIC = ("market_only", "factor_only", "both")
METHODS = ("static", *DYNAMIC, *(f"static_matched_{m}" for m in DYNAMIC))


def method_weights(states: pd.Series, rs63: pd.Series, skipped: pd.DataFrame, cfg) -> pd.DataFrame:
    wc = cfg.weights_mom
    mo = wc.market_only.model_dump()
    market = states.map(lambda s: mo.get(s, wc.static)).astype(float)
    fo = wc.factor_only
    factor = rs63.map(lambda r: fo.mom_stronger if r > 0 else fo.lv_stronger if r < 0 else fo.neutral)
    factor = factor.where(rs63.notna(), fo.neutral).astype(float)
    w = pd.DataFrame(index=states.index)
    w["static"] = float(wc.static)
    w["market_only"] = market
    w["factor_only"] = factor
    w["both"] = (market + factor) / 2.0
    for m in DYNAMIC:
        w[f"static_matched_{m}"] = float(w[m].mean())
    w = w[list(METHODS)]
    sk = skipped.reindex(w.index).fillna(False)
    w.loc[sk["mom"].astype(bool) & ~sk["lv"].astype(bool)] = 0.0
    w.loc[sk["lv"].astype(bool) & ~sk["mom"].astype(bool)] = 1.0
    w.loc[sk["mom"].astype(bool) & sk["lv"].astype(bool)] = np.nan  # both skipped -> all cash
    return w


def combine_stock_weights(w_mom: float, mom: pd.Series, lv: pd.Series) -> pd.Series:
    """w_i = w_MOM * w_i^MOM + (1 - w_MOM) * w_i^LV; overlapping names add up."""
    a = mom.mul(w_mom) if len(mom) else pd.Series(dtype=float)
    b = lv.mul(1.0 - w_mom) if len(lv) else pd.Series(dtype=float)
    out = a.add(b, fill_value=0.0)
    return out[out > 0]
