"""Descriptive portfolio folds. Fixed rules, independent accounts, no method selection or WF gate."""

from dataclasses import replace

import numpy as np
import pandas as pd

from src.engine import INVESTABLE, build_portfolios, run_core


def splits(monthly, holdout):
    """Expanding full calendar years, with no partial year counted as a training year."""
    g = monthly.sort_values("holding").reset_index(drop=True)
    if g.empty or g.holding.max() >= pd.Timestamp(holdout):
        raise ValueError("Development years only")
    dates = pd.DatetimeIndex(g.holding)
    if (not dates.to_period("M").equals(pd.period_range(dates.min(), dates.max(), freq="M"))
            or not (pd.DatetimeIndex(g.decision).to_period("M") + 1).equals(dates.to_period("M"))
            or not pd.DatetimeIndex(g.decision.iloc[1:]).equals(dates[:-1])
            or g.state.isna().any() or not g.quarter.eq(g.holding.dt.quarter).all()):
        raise ValueError("Wrong holding or decision calendar")
    first = dates.min().year + int(dates.min().month != 1)
    last = dates.max().year - int(dates.max().month != 12)
    if last < first + 5:
        raise ValueError("Need five full train years and one test year")
    for year in range(first + 5, last + 1):
        train = g[(dates.year >= first) & (dates.year < year)]
        test = g[dates.year == year]
        if len(train) != (year - first) * 12 or len(test) != 12 or train.holding.max() != test.decision.min():
            raise ValueError("Boundary mismatch")
        yield year, train, test


def simulate_window(md, cfg, frame):
    dates = frame.decision.tolist()
    core = run_core(md, cfg, dates, frame.holding.iloc[-1])
    if not np.array_equal(core["states"].state, frame.state):
        raise ValueError("Market state changed")
    port = build_portfolios(md, core, INVESTABLE)
    windows = {}
    for method in INVESTABLE:
        res = port.run(method, cfg.costs_bps.base, "base", cfg.data.delist_haircut.base, cfg.gates.accounting_tol)
        monthly = port.monthly(res)
        if (not np.array_equal(monthly.date, frame.holding) or res.nav.iloc[0] != 1
                or not np.isfinite(res.nav).all() or res.nav.min() <= 0):
            raise ValueError("Invalid portfolio path")
        rows = frame[["decision", "holding", "state", "quarter"]].copy()
        rows["net"] = monthly.ret.to_numpy()
        rows["mom_weight"] = core["w_mom"][method].to_numpy()
        windows[method] = rows, float((res.nav / res.nav.cummax() - 1).min())
    return windows


def fit_history(train):
    """Fit only on monthly returns known by the December decision."""
    groups = train.groupby(["quarter", "state"]).net.agg(["mean", "count"])
    return train.net.mean(), groups[groups["count"] >= 3]["mean"].to_dict(), groups["count"].to_dict()


def evaluate(md, cfg, monthly):
    if md.allow_holdout:
        raise ValueError("Development only")
    # Do not let termination flags inferred from later prices trigger a forced sale in any fold.
    dev = replace(md, status=md.status.iloc[:0].copy())
    results, detail = [], []
    for year, train, test in splits(monthly, cfg.holdout_start):
        print(f"Portfolio train {train.holding.min().year}-{year-1} ({len(train)} months), test {year}", flush=True)
        history = simulate_window(dev, cfg, train)
        fits = {m: fit_history(history[m][0]) for m in INVESTABLE}
        future = simulate_window(dev, cfg, test)
        for m in INVESTABLE:
            base, estimates, counts = fits[m]
            tr = history[m][0]
            rows, drawdown = future[m]
            rows["year"] = year
            rows["method"] = m
            keys = list(zip(rows.quarter, rows.state, strict=True))
            rows["train_n"] = [counts.get(k, 0) for k in keys]
            rows["conditional"] = [estimates.get(k, np.nan) for k in keys]
            rows["unconditional"] = base
            rows["static"] = future["static"][0].net
            valid = rows[rows.conditional.notna()]
            detail.append(rows)
            results.append(dict(
                year=year, method=m, train_start=train.holding.min(), train_end=train.holding.max(),
                train_months=len(tr), test_start=test.holding.min(), test_end=test.holding.max(),
                test_months=len(rows), train_cagr=(1 + tr.net).prod() ** (12 / len(tr)) - 1,
                test_return=(1 + rows.net).prod() - 1, static_return=(1 + rows.static).prod() - 1,
                max_drawdown=drawdown, down=int(rows.state.str.startswith("down").sum()), matched=len(valid),
                mae=(valid.net - valid.conditional).abs().mean(),
                baseline_mae=(valid.net - valid.unconditional).abs().mean(),
            ))
    return pd.DataFrame(results), pd.concat(detail, ignore_index=True)
