"""S4 signals (CLAUDE.md §2.3). Everything is read through a PITView at T.

MOM = P[T-21] / P[T-252] - 1, needs >= 220 valid daily returns in the 252 days ending at T.
LV  = -std(daily returns over the 63 days ending at T, ddof=1), needs >= 55 valid returns.
A member is eligible for a factor when it has a price at T and the factor's value is defined.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ("mom", "lv")


def compute_signals(view, ids, cfg) -> pd.DataFrame:
    ids = list(ids)
    lb, skip = cfg.factors.momentum.lookback, cfg.factors.momentum.skip
    win = cfg.factors.low_vol.window
    n_rows = max(lb, win) + 1
    adj = view.tail("adj_close", n_rows, ids=ids)
    out = pd.DataFrame(index=pd.Index(ids, name="id"))
    if len(adj) == 0:
        for c in ("priced", "mom_eligible", "lv_eligible"):
            out[c] = False
        for c in ("mom", "lv", "mom_n", "lv_n"):
            out[c] = np.nan
        return out
    a = adj.to_numpy(dtype="float64")
    rets = a[1:] / a[:-1] - 1.0
    out["priced"] = np.isfinite(a[-1])

    if len(a) >= lb + 1:
        r_mom = rets[-lb:]
        out["mom_n"] = np.isfinite(r_mom).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["mom"] = a[-1 - skip] / a[-1 - lb] - 1.0
    else:
        out["mom_n"] = 0
        out["mom"] = np.nan
    if len(a) >= win + 1:
        r_lv = rets[-win:]
        n_lv = np.isfinite(r_lv).sum(axis=0)
        out["lv_n"] = n_lv
        with np.errstate(invalid="ignore"):
            sd = pd.DataFrame(r_lv).std(ddof=1).to_numpy()
        out["lv"] = -sd
    else:
        out["lv_n"] = 0
        out["lv"] = np.nan

    out["mom_eligible"] = out["priced"] & np.isfinite(out["mom"]) & (out["mom_n"] >= cfg.factors.momentum.min_obs)
    out["lv_eligible"] = out["priced"] & np.isfinite(out["lv"]) & (out["lv_n"] >= cfg.factors.low_vol.min_obs)
    return out


def quintiles(s: pd.Series) -> pd.Series:
    """Ordinal rank r = 1..N (ties broken by id ascending), q = floor((r-1)*5/N)+1; Q5 = top."""
    s = s.dropna()
    n = len(s)
    if n == 0:
        return pd.Series(dtype="float64")
    order = sorted(s.index, key=lambda i: (s[i], i))
    r = pd.Series(np.arange(1, n + 1), index=order)
    q = np.floor((r - 1) * 5 / n).astype(int) + 1
    return q.reindex(s.index)


def score_month(view, ids, cfg) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Signals + percentile ranks (0-100, average ties) + quintiles for members `ids` at view.as_of."""
    sig = compute_signals(view, ids, cfg)
    skipped = {}
    for f in FACTORS:
        elig = sig[f"{f}_eligible"]
        sig[f"{f}_pct"] = np.nan
        sig[f"{f}_q"] = np.nan
        if elig.sum() < cfg.universe.min_eligible:
            skipped[f] = True
            continue
        skipped[f] = False
        vals = sig.loc[elig, f]
        sig.loc[elig, f"{f}_pct"] = vals.rank(method="average", pct=True) * 100.0
        sig.loc[elig, f"{f}_q"] = quintiles(vals).astype(float)
    return sig, skipped
