"""Seeded synthetic S&P-like market (CLAUDE.md §15).

Writes the same raw snapshot layout that `run_lab.py fetch` writes for real data, so the fixture
exercises the real build code:

    <root>/data/snapshots/fixture/raw/constituents.csv        (fja05680 format: date,tickers)
    <root>/data/snapshots/fixture/raw/prices/<YAHOO>.csv      (yfinance columns, auto_adjust=False)
    <root>/data/snapshots/fixture/raw/index/GSPC.csv, SPY.csv
    <root>/data/snapshots/fixture/raw/dtb3.csv                (FRED format, '.' = missing, percent)
    <root>/data/snapshots/fixture/raw/F-F_Momentum_Factor_CSV.zip
    <root>/data/snapshots/fixture/raw/missing_tickers.csv
    <root>/data/snapshots/fixture/manifest.json
    <root>/data/ticker_map.csv   (stands in for the human-confirmed map)
    <root>/data/overrides.csv    (one human override, with a reason)

Planted effects: persistent stock drifts (momentum), dispersed idiosyncratic vols (low vol),
market regimes that produce all four states. Special cases are named in SPECIAL.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SPECIAL = {
    "split": "SPLT",          # 2:1 split
    "dividend": "DIVD",       # one cash dividend
    "terminated": "TERM",     # prices stop mid-2017 while (likely) held
    "gap": "GAPP",            # 9 missing days, then prices resume
    "pending": "PEND",        # prices stop a few days before the dev data end
    "renamed_old": "OLDN",    # removed and replaced by NEWN the same day, no Yahoo data
    "renamed_new": "NEWN",
    "reused": "REUS",         # member 2014-2016 (old company), Yahoo data only from 2018
    "missing_open": "MOPN",   # Open missing on one T+1 day
    "zero_volume": "ZVOL",    # 7 days of zero volume (quality flag)
    "bad_tick": "BADP",       # one day with price 0 (quality flag + override)
    "no_data": "GONE",        # member early on, no Yahoo data at all
    "dotted": "BF.B",         # '.' in constituents, '-' on Yahoo
    "other_security": "S50",  # Yahoo series under this ticker is a tiny, different security
}
PLANTED = {"reversal": "-ts_sum(ret, 21)"}  # make_synthetic(planted=...) -> a DSL formula that finds it

START, END = "2014-01-01", "2021-12-31"
SPLIT_DAY = "2017-06-15"
DIV_DAY = "2017-03-15"
TERM_LAST = "2017-08-15"
GAP_DAYS = ("2017-04-03", "2017-04-13")
PEND_LAST = "2019-12-24"
REUS_FIRST = "2018-03-01"
MOPN_DAY = "2017-03-01"       # T+1 of T = 2017-02-28
ZVOL_DAYS = ("2016-05-02", "2016-05-10")
BADP_DAY = "2016-11-15"
RENAME_DAY = "2016-09-01"


def _calendar() -> pd.DatetimeIndex:
    days = pd.bdate_range(START, END)
    # a few market holidays so month-ends are not always calendar month-ends
    hol = pd.to_datetime(["2014-12-25", "2015-12-25", "2016-12-26", "2017-12-25", "2018-12-25",
                          "2019-12-25", "2020-12-25", "2021-12-24", "2015-07-03", "2016-01-01",
                          "2017-01-02", "2018-01-01", "2019-01-01", "2020-01-01", "2021-01-01"])
    return days.difference(hol)


def _market_returns(days: pd.DatetimeIndex, rng) -> np.ndarray:
    n = len(days)
    drift = np.full(n, 0.0005)
    vol = np.full(n, 0.007)

    def seg(a, b, d, v):
        m = (days >= a) & (days <= b)
        drift[m], vol[m] = d, v

    seg("2015-08-10", "2016-02-12", -0.0025, 0.016)   # down + stress
    seg("2016-06-20", "2016-07-08", -0.002, 0.018)    # short shock
    seg("2017-05-01", "2017-07-31", 0.0002, 0.012)    # calmer-ish volatile summer
    seg("2018-01-29", "2018-02-28", -0.002, 0.020)    # vol spike, still up trend
    seg("2018-09-24", "2019-01-04", -0.0035, 0.015)   # down + stress
    seg("2019-05-01", "2019-06-14", -0.0012, 0.010)   # mild down
    seg("2020-02-20", "2020-03-23", -0.009, 0.040)    # holdout crash
    return drift + vol * rng.standard_normal(n)


def _membership_rows() -> list[tuple[str, list[str]]]:
    base = [f"S{i:02d}" for i in range(1, 59)] + [
        "BF.B", "SPLT", "DIVD", "TERM", "GAPP", "OLDN", "REUS", "MOPN", "ZVOL", "BADP", "GONE"]
    changes = [
        ("2016-01-04", ["GONE"], ["PEND"]),
        ("2016-06-30", ["REUS"], ["S59"]),
        (RENAME_DAY, ["OLDN"], ["NEWN"]),
        ("2017-03-01", ["S01"], ["S60"]),
        ("2017-08-21", ["TERM"], ["S61"]),
        ("2018-06-01", ["S02"], ["REUS"]),
        ("2018-11-01", ["S06"], ["S62"]),
        ("2019-03-01", ["S03"], ["S63"]),
        ("2019-09-03", ["S07"], ["S64"]),
        ("2020-06-01", ["S04"], ["S65"]),
        ("2021-03-01", ["S05"], ["S66"]),
        ("2021-06-01", ["S08"], ["S67"]),
    ]
    rows = [("2014-01-02", sorted(base))]
    cur = set(base)
    for d, out, inn in changes:
        cur = (cur - set(out)) | set(inn)
        rows.append((d, sorted(cur)))
    return rows


def _write_csv(df: pd.DataFrame, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, lineterminator="\n", **kw)


def _plant_reversal(rets: np.ndarray, month_idx: np.ndarray, strength: float) -> np.ndarray:
    """E5 test signal: next month's drift is -strength x this month's return (one-month reversal)."""
    out = rets.copy()
    prev = None
    for j in range(int(month_idx.max()) + 1):
        mask = month_idx == j
        if prev is not None:
            out[mask] += -strength * prev / mask.sum()
        prev = float(np.prod(1 + out[mask]) - 1)
    return out


def _stock_frame(days, rets, rng, start_px, *, split_day=None, div_day=None, div_amt=0.0):
    """Raw (unadjusted) OHLC + Yahoo-style Adj Close from daily economic returns."""
    n = len(days)
    close = np.empty(n)
    opn = np.empty(n)
    splits = np.zeros(n)
    divs = np.zeros(n)
    prev = start_px
    for t in range(n):
        k = 1.0
        d = 0.0
        if split_day is not None and days[t] == split_day:
            k = 2.0
            splits[t] = 2.0
        if div_day is not None and days[t] == div_day:
            d = div_amt
            divs[t] = div_amt
        base = prev / k - d
        overnight = 0.002 * rng.standard_normal()
        opn[t] = base * (1 + overnight)
        close[t] = (prev * (1 + rets[t])) / k - d
        prev = close[t]
    # Yahoo adjustment: multiplier for day t is the product of factors of events after t
    factor = np.ones(n)
    for t in range(1, n):
        f = 1.0
        if splits[t] > 0:
            f *= 1.0 / splits[t]
        if divs[t] > 0:
            f *= 1.0 - divs[t] / close[t - 1]
        factor[t] = f
    mult = np.ones(n)
    for t in range(n - 2, -1, -1):
        mult[t] = mult[t + 1] * factor[t + 1]
    adj = close * mult
    spread = np.abs(0.004 * rng.standard_normal(n))
    high = np.maximum(opn, close) * (1 + spread)
    low = np.minimum(opn, close) * (1 - spread)
    vol = np.round(rng.uniform(5e5, 5e6, n))
    return pd.DataFrame({"Open": opn, "High": high, "Low": low, "Close": close, "Adj Close": adj,
                         "Volume": vol, "Dividends": divs, "Stock Splits": splits},
                        index=pd.DatetimeIndex(days, name="Date"))


def make_synthetic(root, seed: int = 20261127, planted: str | None = None) -> Path:
    root = Path(root)
    rng = np.random.default_rng(seed + 0)
    days = _calendar()
    n = len(days)
    snap = root / "data" / "snapshots" / "fixture"
    raw = snap / "raw"
    (raw / "prices").mkdir(parents=True, exist_ok=True)
    (raw / "index").mkdir(parents=True, exist_ok=True)

    m = _market_returns(days, np.random.default_rng(seed + 1))

    # ---- constituents ----------------------------------------------------
    rows = _membership_rows()
    cons = pd.DataFrame({"date": [d for d, _ in rows], "tickers": [",".join(t) for _, t in rows]})
    _write_csv(cons, raw / "constituents.csv", index=False)
    tickers = sorted(set(",".join(cons["tickers"]).split(",")))

    # ---- stocks --------------------------------------------------------------
    month = days.to_period("M")
    months = month.unique()
    month_idx = np.searchsorted(months.asi8, month.asi8)
    no_file = {SPECIAL["renamed_old"], SPECIAL["no_data"]}
    srng = np.random.default_rng(seed + 2)
    for tk in tickers:
        if tk in no_file:
            continue
        beta = srng.uniform(0.6, 1.4)
        sigma = srng.uniform(0.008, 0.028)
        mu = np.empty(len(months))
        mu[0] = srng.normal(0, 0.02)
        for j in range(1, len(months)):
            mu[j] = 0.85 * mu[j - 1] + srng.normal(0, 0.012)
        if tk == SPECIAL["terminated"]:
            mu[:] = 0.035
        if tk == SPECIAL["missing_open"]:
            mu[: len(months)] = np.abs(mu) + 0.02
        rets = beta * m + mu[month_idx] / 21.0 + sigma * srng.standard_normal(n)
        if planted == "reversal":
            rets = _plant_reversal(rets, month_idx, strength=0.6)
        kw = {}
        if tk == SPECIAL["split"]:
            kw = {"split_day": pd.Timestamp(SPLIT_DAY)}
        if tk == SPECIAL["dividend"]:
            kw = {"div_day": pd.Timestamp(DIV_DAY), "div_amt": 2.0}
        df = _stock_frame(days, rets, np.random.default_rng(seed + 3 + len(tk) * 7 + ord(tk[0])),
                          start_px=float(srng.uniform(20, 120)), **kw)
        if tk == SPECIAL["terminated"]:
            df = df.loc[:TERM_LAST]
        elif tk == SPECIAL["gap"]:
            df = df.drop(df.loc[GAP_DAYS[0]:GAP_DAYS[1]].index)
        elif tk == SPECIAL["pending"]:
            df = df.loc[:PEND_LAST]
        elif tk == SPECIAL["reused"]:
            df = df.loc[REUS_FIRST:]
        elif tk == SPECIAL["missing_open"]:
            df.loc[MOPN_DAY, "Open"] = np.nan
        elif tk == SPECIAL["zero_volume"]:
            df.loc[ZVOL_DAYS[0]:ZVOL_DAYS[1], "Volume"] = 0.0
        elif tk == SPECIAL["bad_tick"]:
            df.loc[BADP_DAY, ["Close", "Adj Close"]] = 0.0
        if tk == SPECIAL["other_security"]:
            orng = np.random.default_rng(seed + 6)
            tiny = 4.0 * np.cumprod(1 + orng.normal(0, 0.04, len(df)))
            for c in ("Open", "High", "Low", "Close", "Adj Close"):
                df[c] = tiny
            df["Volume"] = np.round(orng.uniform(500, 8000, len(df)))
        sym = tk.replace(".", "-")
        _write_csv(df, raw / "prices" / f"{sym}.csv", float_format="%.6f")

    # ---- index, ETF, rates, French ------------------------------------------
    lvl = 2000 * np.cumprod(1 + m)
    prev = np.concatenate([[2000.0], lvl[:-1]])
    gspc = pd.DataFrame({"Open": prev * (1 + 0.001 * rng.standard_normal(n)), "High": lvl * 1.004,
                         "Low": lvl * 0.996, "Close": lvl, "Adj Close": lvl,
                         "Volume": np.round(rng.uniform(2e9, 4e9, n)), "Dividends": 0.0,
                         "Stock Splits": 0.0}, index=pd.DatetimeIndex(days, name="Date"))
    _write_csv(gspc, raw / "index" / "GSPC.csv", float_format="%.6f")
    spy_tr = 200 * np.cumprod(1 + m + 0.00007)
    spy = gspc.copy()
    spy["Close"] = lvl / 10
    spy["Adj Close"] = spy_tr
    spy["Open"] = prev / 10
    _write_csv(spy, raw / "index" / "SPY.csv", float_format="%.6f")

    cal = pd.bdate_range(START, END)
    rate = np.clip(0.5 + np.cumsum(np.random.default_rng(seed + 4).normal(0, 0.01, len(cal))), 0.0, 3.0)
    vals = [f"{v:.2f}" for v in rate]
    for i in range(0, len(vals), 97):
        vals[i] = "."
    _write_csv(pd.DataFrame({"observation_date": cal.strftime("%Y-%m-%d"), "DTB3": vals}),
               raw / "dtb3.csv", index=False)

    frng = np.random.default_rng(seed + 5)
    ff_months = pd.period_range("2014-01", "2021-12", freq="M")
    lines = ["This file was created by make_synthetic.py using a synthetic momentum factor.", "",
             "Missing data are indicated by -99.99.", "", ",Mom   "]
    lines += [f"{p.strftime('%Y%m')},{frng.normal(0.6, 4.0):8.2f}" for p in ff_months]
    lines += ["", "Annual Factors: January-December ", ",Mom   "]
    lines += [f"{y},{frng.normal(7, 15):8.2f}" for y in range(2014, 2022)]
    lines += ["", "Copyright synthetic"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        info = zipfile.ZipInfo("F-F_Momentum_Factor.CSV", date_time=(2022, 1, 1, 0, 0, 0))
        z.writestr(info, "\r\n".join(lines) + "\r\n")
    (raw / "F-F_Momentum_Factor_CSV.zip").write_bytes(buf.getvalue())

    _write_csv(pd.DataFrame({"ticker": sorted(no_file), "reason": "no data returned"}),
               raw / "missing_tickers.csv", index=False)

    # ---- human-side files for the fixture -----------------------------------
    data_dir = root / "data"
    _write_csv(pd.DataFrame({"old": [SPECIAL["renamed_old"]], "new": [SPECIAL["renamed_new"]],
                             "date": [RENAME_DAY], "note": ["fixture rename"]}),
               data_dir / "ticker_map.csv", index=False)
    _write_csv(pd.DataFrame({"id": [SPECIAL["bad_tick"], SPECIAL["bad_tick"]],
                             "date": [BADP_DAY, BADP_DAY], "field": ["close", "adj_close"],
                             "value": ["nan", "nan"], "reason": ["fixture bad tick", "fixture bad tick"]}),
               data_dir / "overrides.csv", index=False)

    from src.data.snapshot import write_snapshot_manifest  # local import: tests-only module

    write_snapshot_manifest(snap, urls={"constituents.csv": "synthetic"}, data_end=str(days[-1].date()),
                            extra={"constituents_file": "synthetic", "constituents_sha": "fixture"})
    return snap
