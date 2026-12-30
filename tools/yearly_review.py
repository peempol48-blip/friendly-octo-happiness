"""Exploratory expanding-window diagnostics on the two fixed factors. No trading or gate selection."""

import numpy as np
import pandas as pd

from src.signals import compute_signals
from src.states import market_state_at

FACTORS = ("mom", "lv")
STATES = ("up_calm", "up_stress", "down_calm", "down_stress")


def monthly_observations(md, cfg, frame):
    """Labels use only the next open and holding month's final close. No imputed exits."""
    if md.allow_holdout or frame.holding.max() >= cfg.holdout_start:
        raise ValueError("Development data only")
    rows = []
    for row in frame.itertuples():
        t, end = row.decision, row.holding
        view = md.panel.view(t)
        state = market_state_at(view, cfg)["state"]
        signals = compute_signals(view, md.members(t), cfg)
        days = md.days[(md.days > t) & (md.days <= end)]
        if days.empty or days[-1] != end or state not in STATES:
            raise ValueError(f"Invalid holding period at {t}")
        entry = md.panel.realized("adj_open", start=days[0], end=days[0]).loc[days[0]]
        exit_px = md.panel.realized("adj_close", start=end, end=end).loc[end]
        change = (exit_px / entry.where(entry > 0) - 1).where(exit_px > 0)
        record = dict(decision=t, holding=end, state=state, quarter=end.quarter, year=end.year)
        for f in FACTORS:
            signal = signals.loc[signals[f + "_eligible"], f]
            aligned = pd.concat([signal, change.reindex(signal.index)], axis=1).dropna()
            record[f + "_missing"] = len(signal) - len(aligned)
            record[f + "_n"] = len(aligned)
            record[f] = (aligned.iloc[:, 0].rank().corr(aligned.iloc[:, 1].rank())
                         if len(aligned) >= cfg.universe.min_eligible else np.nan)
        rows.append(record)
    return pd.DataFrame(rows)


def walk_forward(months, holdout_start, validation_start, min_years=5):
    """Fit historical mean Rank IC by holding quarter and decision state once per year.

    Predictions are conditional on the state observed at each decision. Compare against
    the historical mean without grouping on the exact same scored months.
    """
    data = months.sort_values("holding").reset_index(drop=True)
    if data.empty or min_years < 1 or data.holding.max() >= pd.Timestamp(holdout_start):
        raise ValueError("Invalid history or holdout overlap")
    periods = data.holding.dt.to_period("M")
    if (not pd.DatetimeIndex(data.holding).to_period("M").equals(pd.period_range(periods.min(), periods.max()))
            or not (data.decision.dt.to_period("M") + 1).equals(periods)
            or not data.holding.iloc[:-1].reset_index(drop=True).equals(data.decision.iloc[1:].reset_index(drop=True))
            or not data.state.isin(STATES).all()):
        raise ValueError("Missing, duplicate or misaligned month/state")
    data["year"] = data.holding.dt.year
    data["quarter"] = data.holding.dt.quarter
    first = int(data.year.min()) + int(data.holding.iloc[0].month != 1)
    last = int(data.year.max()) - int(data.holding.iloc[-1].month != 12)
    records = []
    for year in range(first + min_years, last + 1):
        test = data[data.year == year]
        train = data[(data.year >= first) & (data.year < year)]
        if len(test) != 12 or len(train) < 12 * min_years or train.holding.max() > test.decision.min():
            raise ValueError("Insufficient history or training leakage")
        role = "inner" if test.holding.max() < pd.Timestamp(validation_start) else "retrospective"
        # The last training close is observable at the first decision. Execution is next open.
        for f in FACTORS:
            fit = train.groupby(["quarter", "state"])[f].agg(["mean", "count"])
            seasons = train.groupby("quarter")[f].agg(["mean", "count"])
            states = train.groupby("state")[f].agg(["mean", "count"])
            baseline = train[f].mean()
            for row in test.itertuples():
                key = (row.quarter, row.state)
                n = int(fit.at[key, "count"]) if key in fit.index else 0
                # Descriptive floor, not a new research gate. Never substitute a zero for missing support.
                estimate = fit.at[key, "mean"] if n >= 3 else np.nan
                season = seasons.at[row.quarter, "mean"] if seasons.at[row.quarter, "count"] >= 3 else np.nan
                state = (states.at[row.state, "mean"] if row.state in states.index
                         and states.at[row.state, "count"] >= 3 else np.nan)
                actual = getattr(row, f)
                scored = bool(np.isfinite(estimate) and np.isfinite(actual))
                records.append(dict(year=year, quarter=row.quarter, role=role, factor=f,
                                    train_start=train.holding.min(), train_end=train.holding.max(),
                                    train_months=len(train), decision=row.decision, holding=row.holding,
                                    state=row.state, prior_matches=n, estimate=estimate, actual=actual,
                                    baseline=baseline, season=season, regime=state, scored=scored,
                                    error=abs(actual - estimate) if scored else np.nan,
                                    baseline_error=abs(actual - baseline) if scored else np.nan))
    if not records:
        raise ValueError("No complete test year follows the required training history")
    return pd.DataFrame(records)


def annual_table(predictions):
    rows = []
    for (year, factor), g in predictions.groupby(["year", "factor"]):
        down = g.state.str.startswith("down")
        rows.append(dict(year=year, factor=factor, train_months=int(g.train_months.iloc[0]),
                         observed=int(g.actual.count()), down=int(down.sum()), stress=int(g.state.str.endswith("stress").sum()),
                         scored=int(g.scored.sum()), sparse=int(g.prior_matches.lt(3).sum()),
                         no_history=int(g.prior_matches.eq(0).sum()), mean_ic=g.actual.mean(),
                         mae=g.error.mean(), baseline_mae=g.baseline_error.mean(), role=g.role.iloc[0]))
    return pd.DataFrame(rows)


def comparison(predictions):
    """Compare like-for-like, with explicit denominator and a separate row per factor."""
    rows = []
    for (role, f), group in predictions.groupby(["role", "factor"]):
        for model in ("season", "regime", "estimate"):
            g = group.dropna(subset=[model, "actual", "baseline"])
            rows.append(dict(role=role, factor=f, model=model, matched=len(g), total=len(group),
                             mae=(g[model] - g.actual).abs().mean(),
                             baseline_mae=(g.baseline - g.actual).abs().mean()))
    return pd.DataFrame(rows)
