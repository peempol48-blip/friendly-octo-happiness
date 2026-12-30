"""One chronological book per strategy. Trades at scheduled opens only."""

from collections import Counter

import numpy as np
import pandas as pd

from .study import blocks


def select(g, model, policy, rng):
    g = g[g.valid_input].copy()
    if model == "M6":
        g = g[g.status == "Candidate"].copy()
    if model == "M1":
        score = g.mom20
    elif model == "Sector":
        score = g.sector_strength
    elif model == "Equal":
        score = pd.Series(1.0, index=g.index)
    elif model.startswith("Random"):
        scores = dict(zip(sorted(g.security_id.unique()), rng.random(g.security_id.nunique())))
        score = g.security_id.map(scores)
    elif model == "M6Rank":
        score = g.M6
    elif model == "M6":
        score = g.expected_net
    else:
        score = g[model]
    g = (
        g.assign(score=score)
        .dropna(subset=["score"])
        .sort_values(["score", "security_id", "cluster"], ascending=[False, True, True])
        .drop_duplicates("security_id")
    )
    weights = {}
    used = Counter()
    for r in g.itertuples():
        w = min(policy.max_position_weight, policy.max_sector_weight - used[r.sector], 1 / policy.top_k)
        if w > 1e-10:
            weights[r.security_id] = w
            used[r.sector] += w
        if len(weights) == policy.top_k:
            break
    return weights


def targets(pred, c):
    primary = pred[pred.horizon == 1]
    by_day = dict(list(primary.groupby("entry")))
    models = ["M1", "M2", "M3", "M4", "M5", "M6", "M6Rank", "Sector", "Equal"] + [
        f"Random{i}" for i in range(c.validation.seed_random_repeats)
    ]
    rng = np.random.default_rng(c.seed)
    orders = {
        name: {day: select(g, name, c.policy, rng) for day, g in by_day.items()} for name in models
    }
    # Isolate stock selection by giving M2 the exposure selected by M6.
    orders["MatchedM2"] = {}
    for day, w in orders["M6"].items():
        baseline = orders["M2"][day]
        scale = sum(w.values()) / sum(baseline.values()) if baseline else 0.0
        orders["MatchedM2"][day] = {sid: v * min(scale, 1.0) for sid, v in baseline.items()}
    orders["M0"] = {day: {"SPY": 1.0} for day in by_day}
    orders["MatchedSPY"] = {day: {"SPY": sum(w.values())} for day, w in orders["M6"].items()}
    return orders


def simulate(m, c, targets, name, bps):
    start, stop = m.clock.bounds(c.splits.holdout)
    rate = bps / 10000
    cash = float(c.policy.initial_cash)
    held = {}
    ledger = []
    daily = []
    prev = cash
    buyhold = name == "BuyHoldSPY"
    for i in range(start, stop):
        traded = fees = buy_fees = 0.0

        def log(sid, side, qty, price, fee, cash, i=i):
            ledger.append(
                {
                    "model": name,
                    "bps": bps,
                    "session": i,
                    "time": m.clock.opens[i],
                    "security_id": sid,
                    "side": side,
                    "quantity": qty,
                    "price": price,
                    "fee": fee,
                    "cash": cash,
                }
            )

        for sid, qty in list(held.items()):
            j = m.loc[sid]
            qty *= m.split[i, j]
            held[sid] = qty
            cash += qty * m.div[i, j]
            if buyhold and i < stop - 1:
                continue
            price = m.open[i, j]
            if not np.isfinite(price):
                raise ValueError(f"Unsettled exit {sid} on {m.clock.days[i]}: cannot certify portfolio")
            fee = qty * price * rate
            cash += qty * price - fee
            traded += qty * price
            fees += fee
            log(sid, "sell", qty, price, fee, cash)
            del held[sid]
        nav = cash + sum(q * m.open[i, m.loc[s]] for s, q in held.items())
        if i < stop - 1:
            # Reserve entry fees pro rata when all capital would otherwise be committed.
            orders = targets.get(i, {})
            budget = cash / max(1.0, sum(orders.values()) * (1 + rate))
            for sid, weight in orders.items():
                if weight <= 0:
                    continue
                j = m.loc[sid]
                price = m.open[i, j]
                if not np.isfinite(price):
                    log(sid, "unfilled", 0, np.nan, 0, cash)
                    continue
                qty = budget * weight / price
                if not c.policy.allow_fractional:
                    qty = np.floor(qty)
                if qty == 0:
                    continue
                fee = qty * price * rate
                cash -= qty * price + fee
                held[sid] = qty
                buy_fees += fee
                traded += qty * price
                fees += fee
                log(sid, "buy", qty, price, fee, cash)
        value = sum(q * m.open[i, m.loc[s]] for s, q in held.items())
        equity = value + cash
        if cash < -1e-6 or not np.isfinite(equity) or not np.isclose(nav - buy_fees, equity):
            raise ArithmeticError("Cash/holdings reconciliation")
        daily.append(
            {
                "model": name,
                "bps": bps,
                "session": i,
                "date": m.clock.days[i],
                "cash": max(0.0, cash),
                "holdings": value,
                "positions": len(held),
                "nav": equity,
                "fees": fees,
                "turnover": traded / prev,
                "ret": equity / prev - 1,
            }
        )
        prev = equity
    return pd.DataFrame(daily), ledger


def evaluate(pred, m, c):
    order = targets(pred, c)
    start, stop = m.clock.bounds(c.splits.holdout)
    order["BuyHoldSPY"] = {start: {"SPY": 1.0}}
    books = []
    trades = []
    stats = {}
    for bps in [c.policy.one_way_cost_bps, *c.policy.cost_stress_bps]:
        for name, tgt in order.items():
            if bps != c.policy.one_way_cost_bps and name not in ("M6", "M2", "MatchedSPY"):
                continue
            book, records = simulate(m, c, tgt, name, bps)
            books.append(book)
            trades.extend(records)
            vol = book.ret.std()
            stats[f"{name}@{bps:g}"] = {
                "total": book.nav.iloc[-1] / c.policy.initial_cash - 1,
                "drawdown": (book.nav / book.nav.cummax().clip(lower=c.policy.initial_cash) - 1).min(),
                "sharpe": book.ret.mean() / vol * np.sqrt(252) if vol else None,
                "turnover": book.turnover.sum(),
                "fees": book.fees.sum(),
                "fills": sum(t["side"] == "buy" for t in records),
            }
    portfolio = pd.concat(books, ignore_index=True)
    records = pd.DataFrame(trades)
    # Reassign buy and sell fees to each one-session cohort. Normalize by NAV before each purchase.
    base = records[records.bps == c.policy.one_way_cost_bps] if len(records) else records
    days = sorted(i for i in order["M6"] if start <= i < stop - 1)
    daily = portfolio[portfolio.bps == c.policy.one_way_cost_bps].pivot(
        index="session", columns="model", values="nav"
    )

    def cohorts(model):
        fees = (
            base[(base.model == model) & (base.side == "buy")].groupby("session").fee.sum()
            if len(base)
            else {}
        )
        wealth = daily[model]
        return np.array(
            [(wealth.at[i + 1] + fees.get(i + 1, 0)) / (wealth.at[i] + fees.get(i, 0)) - 1 for i in days]
        )

    paired = cohorts("M6") - cohorts("M2")
    # Bundle all checkpoints of a cluster and merge intersecting cohorts.
    ranges = (
        pred[(pred.horizon == 1) & pred.entry.isin(days)]
        .groupby("cluster")
        .agg(a=("entry", "min"), b=("exit", "max"))
    )
    groups = blocks(list(zip(ranges.a, ranges.b)))
    codes = {day: k for (_, r), k in zip(ranges.iterrows(), groups) for day in range(int(r.a), int(r.b))}
    groups = np.array([codes[i] for i in days], dtype=int)
    count = len(set(groups))
    lo = hi = None
    if count >= c.validation.min_independent_groups:
        rng = np.random.default_rng(c.seed)
        draws = rng.integers(0, count, (c.models.bootstrap_reps, count))
        sims = np.bincount(groups, paired)[draws].sum(axis=1) / np.bincount(groups)[draws].sum(axis=1)
        lo, hi = np.quantile(sims, [0.025, 0.975])
    wins = daily.M6.iloc[-1] > daily.MatchedSPY.iloc[-1]
    gate = {
        "primary": "M6_vs_M2",
        "sessions": len(days),
        "blocks": count,
        "paired_mean": paired.mean() if len(days) else None,
        "lower": lo,
        "upper": hi,
        "beats_matched_spy": bool(wins),
        "alpha": "ALPHA_NOT_ESTABLISHED",
    }
    if (
        c.mode == "research"
        and lo is not None
        and lo > 0
        and wins
        and len(base) > 0
        and not base.side.eq("unfilled").any()
        and base[(base.model == "M6") & (base.side == "buy")].session.nunique()
        >= c.validation.min_independent_groups
        and not m.tables["edges"].empty
    ):
        gate["alpha"] = "QUALIFIED_OOS_EVIDENCE"
    return portfolio, records, stats, gate
