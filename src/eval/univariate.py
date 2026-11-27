"""Factor ranking metrics (CLAUDE.md §11): forward returns, Rank IC, quintile returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.robust import nw_t


def spearman_ic(signal: pd.Series, ret: pd.Series) -> float:
    df = pd.concat([signal.rename("s"), ret.rename("r")], axis=1).dropna()
    if len(df) < 3:
        return float("nan")
    return float(df["s"].rank().corr(df["r"].rank()))


def ic_summary(ic: pd.Series, lag: int) -> dict:
    ic = pd.Series(ic, dtype=float).dropna()
    sd = ic.std(ddof=1) if len(ic) > 1 else float("nan")
    return {"mean": float(ic.mean()) if len(ic) else float("nan"), "nw_t": nw_t(ic.values, lag),
            "icir": float(ic.mean() / sd * np.sqrt(12)) if sd and np.isfinite(sd) and sd > 0 else float("nan"),
            "n": int(len(ic))}


def forward_returns(panel, ids, t, t_next, period_end, status: pd.DataFrame, haircut: float,
                    allow_holdout: bool = False) -> pd.Series:
    """R = adj_open(T'+1)/adj_open(T+1) - 1. Entry at the first open after T; exit at the first open
    after T' when that day is inside the period, else at adj_close(T') (the period's last valuation).
    A name that terminates in between exits at adj_close(last day) * (1 + haircut)."""
    days = panel.dates
    i_t = days.searchsorted(t, side="right")
    i_n = days.searchsorted(t_next, side="right")
    end = min(i_n, len(days) - 1)
    window = days[i_t:end + 1]
    if len(window) == 0:
        return pd.Series(np.nan, index=ids)
    exit_day_in_period = i_n < len(days) and days[i_n] <= pd.Timestamp(period_end)
    ao = panel.realized("adj_open", end=window[-1], start=window[0], allow_holdout=allow_holdout).reindex(columns=ids)
    ac = panel.realized("adj_close", end=window[-1], start=window[0], allow_holdout=allow_holdout).reindex(columns=ids)
    entry = ao.iloc[0]
    if exit_day_in_period:
        exit_px = ao.iloc[-1]
        last_close = ac.loc[:t_next].ffill().iloc[-1]
        exit_px = exit_px.fillna(last_close)
    else:
        exit_px = ac.loc[:t_next].ffill().iloc[-1]
    st = status.set_index("id")
    term = st[(st["status"] == "terminated") & (st["last_date"] >= t) & (st["exit_date"] <= window[-1])]
    for i in term.index.intersection(pd.Index(ids)):
        last = st.at[i, "last_date"]
        px = panel.realized("adj_close", end=last, start=last, allow_holdout=allow_holdout)[i].iloc[-1]
        exit_px[i] = px * (1 + haircut)
    return exit_px / entry - 1.0


def quintile_table(scores_t: pd.DataFrame, fwd: pd.Series, factor: str) -> dict:
    s = scores_t[scores_t[f"{factor}_eligible"]]
    r = fwd.reindex(s["id"]).values
    q = s[f"{factor}_q"].values
    out = {}
    for k in range(1, 6):
        v = r[(q == k) & np.isfinite(r)]
        out[f"Q{k}"] = float(v.mean()) if len(v) else float("nan")
    return out
