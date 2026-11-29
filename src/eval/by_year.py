"""Per-year breakdown of a run (descriptive; read from the run's own monthly files, never a new trial).

A row is a calendar year of *holding* months: the decision at T (a month-end) is held over the month after T,
so the December decision counts in the next year. Market state and trend are the ones at T.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

BY_YEAR_COLS = ["year", "yr_months", "yr_down", "yr_stress", "yr_ew", "yr_mom_ic", "yr_lv_ic", "yr_mom_q5q1",
                "yr_lv_q5q1"]


def _year(dates) -> pd.Series:
    return (pd.to_datetime(pd.Series(dates)).dt.to_period("M") + 1).dt.year.to_numpy()


def yearly_table(quintile_returns: pd.DataFrame, ic_series: pd.DataFrame) -> pd.DataFrame:
    q = quintile_returns.copy()
    q["year"] = _year(q["date"])
    ic = ic_series.copy()
    ic["year"] = _year(ic["date"])
    mom, lv = q[q["factor"] == "mom"], q[q["factor"] == "lv"]
    g = mom.groupby("year")
    out = pd.DataFrame({
        "yr_months": g.size(),
        "yr_down": g["trend"].apply(lambda s: int((s == "down").sum())),
        "yr_stress": g["state"].apply(lambda s: int(s.astype(str).str.endswith("stress").sum())),
        "yr_ew": g["ew"].mean(),
        "yr_mom_ic": ic[ic["factor"] == "mom"].groupby("year")["ic"].mean(),
        "yr_lv_ic": ic[ic["factor"] == "lv"].groupby("year")["ic"].mean(),
        "yr_mom_q5q1": g["q5_q1"].mean(),
        "yr_lv_q5q1": lv.groupby("year")["q5_q1"].mean(),
    })
    out.index.name = "year"
    return out.reset_index()[BY_YEAR_COLS]


def write_by_year(run_dir) -> Path:
    d = Path(run_dir)
    t = yearly_table(pd.read_parquet(d / "quintile_returns.parquet"), pd.read_parquet(d / "ic_series.parquet"))
    p = d / "by_year.csv"
    t.to_csv(p, index=False, lineterminator="\n")
    return p
