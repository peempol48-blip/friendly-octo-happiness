"""All-session audit. This diagnostic never generates orders or determines the alpha gate."""

import numpy as np
import pandas as pd

from .study import blocks

SCENARIOS = (
    "rotation",
    "selloff",
    "spillover",
    "rebound",
    "narrow",
    "gap",
    "unpriced",
    "overlap",
    "identity",
    "novel",
)


def classify(
    leader, peers, gap, prev, benchmark, *, linked=False, overlap=False, identity=False, novel=False
):
    """Fixed illustrative thresholds for monitoring, independent of model similarity."""
    peers = np.array(peers, dtype=float)
    labels = []
    if not np.isfinite([leader, benchmark, gap]).all() or not len(peers) or not np.isfinite(peers).all():
        labels.append("unpriced")
    else:
        breadth = (peers > 0).mean()
        if leader <= -0.02 and breadth > 0.5:
            labels.append("rotation")
        if benchmark <= -0.01 and breadth < 0.3:
            labels.append("selloff")
        if prev <= -0.02 and leader >= 0.02:
            labels.append("rebound")
        if benchmark > 0 and breadth < 0.4:
            labels.append("narrow")
        if abs(gap) >= 0.02:
            labels.append("gap")
    for name, flag in [
        ("spillover", linked),
        ("overlap", overlap),
        ("identity", identity),
        ("novel", novel),
    ]:
        if flag:
            labels.append(name)
    return labels


def timing(reference, alert, feed_ok=True):
    if not feed_ok:
        return "unavailable"
    if reference is None:
        return "no_reference" if alert is None else "unmatched"
    if alert is None:
        return "missed"
    return "on_time" if alert <= reference else "late"


def daily_watch(m, c, updates, pred):
    """Compare first event checkpoint with a separate reference based on event_time.
    The supplied event table is not an independent human-labelled full market census.
    """
    start, end = m.clock.bounds(c.splits.holdout)
    clock = m.clock
    first = updates.sort_values("available_at").drop_duplicates("event_cluster_id").copy()
    first["reference"] = clock.checks.searchsorted(first.event_time)
    groups = {q: g for q, g in first.groupby("reference")}
    at = pred[(pred.horizon == 1) & (pred.offset == 0)]
    alerts = at.groupby("cluster").checkpoint.min().to_dict()
    by_q = {q: g for q, g in at.groupby("checkpoint")}
    past = set(updates[updates.q < clock.bounds(c.splits.train)[1]].event_family)
    rows = []
    for q in range(start, end):
        # Prior 20-session winner is a proxy, not an index weight or a parent holding.
        members = m.universe(q - 1)
        ranked = [j for j in sorted(members) if np.isfinite(m.mom20[q - 1, j])]
        leader = max(ranked, key=lambda j: m.mom20[q - 1, j]) if ranked else None
        js = [j for j in members if j != leader]
        peers = m.ret[q, js]
        current = m.universe(q)
        refs = groups.get(q, first.iloc[:0])
        batch = by_q.get(q, at.iloc[:0])
        statuses = [timing(q, alerts.get(k)) for k in refs.event_cluster_id]
        # These are descriptive tags only. Never pass this table into prediction.
        linked = batch[
            (batch.competitor.notna() | batch.supplier.notna() | batch.customer.notna())
            & (batch.relative.abs() >= 0.02)
        ]
        ret, gap, prev = (
            (m.ret[q, leader], m.gap[q, leader], m.ret[q - 1, leader])
            if leader is not None
            else (np.nan,) * 3
        )
        tags = classify(
            ret,
            peers,
            gap,
            prev,
            m.ret[q, -1],
            linked=len(linked) > 0,
            overlap=len(refs) > 1
            or len(batch.cluster.unique()) > 1
            or (len(batch) > 0 and batch.event_id.nunique() > 1)
            or (updates.q.eq(q).sum() > 1),
            identity=set(members) != set(current),
            novel=bool(set(batch.family) - past),
        )
        valid = "unpriced" not in tags
        shock = any(t in tags for t in ("rotation", "selloff", "rebound", "gap", "narrow"))
        rows.append(
            {
                "date": clock.days[q],
                "session": q,
                "quarter": clock.days[q].quarter,
                "regime": "up"
                if m.mom20[q - 1, -1] > 0
                else "down"
                if m.mom20[q - 1, -1] < 0
                else "flat_or_missing",
                "leader": m.ids[leader] if leader is not None else None,
                "leader_return": ret,
                "breadth": (peers > 0).mean() if valid else np.nan,
                "expected": len(members),
                "observed": int(np.isfinite(m.ret[q, list(members)]).sum()),
                "scenarios": "|".join(tags),
                "reference_events": len(refs),
                "alerts": len(batch.cluster.unique()),
                "on_time": statuses.count("on_time"),
                "late": statuses.count("late"),
                "missed": statuses.count("missed"),
                "price_signal": shock,
                "price_valid": valid,
                "feed": "fixture" if c.mode == "fixture" else "unverified",
                "price_silent": shock and batch.empty,
            }
        )
    days = pd.DataFrame(rows)
    if not (days.reference_events == days.on_time + days.late + days.missed).all():
        raise ValueError("Reference totals")
    quiet = days.price_valid & days.reference_events.eq(0) & days.alerts.eq(0)
    counts = {
        key: int(days.scenarios.str.split("|").map(lambda a, key=key: key in a).sum())
        for key in SCENARIOS
    }
    cells = (
        days.groupby(["quarter", "regime"])
        .size()
        .reindex(
            pd.MultiIndex.from_product(
                [[1, 2, 3, 4], ["up", "down", "flat_or_missing"]], names=["quarter", "regime"]
            ),
            fill_value=0,
        )
        .rename("days")
        .reset_index()
    )
    return days, {
        "sessions": len(days),
        "reference_events": days.reference_events.sum(),
        "on_time": days.on_time.sum(),
        "late": days.late.sum(),
        "missed": days.missed.sum(),
        "price_silent": days.price_silent.sum(),
        "quiet_days": quiet.sum(),
        "unknown_prices": (~days.price_valid).sum(),
        "quiet_signals": days.loc[quiet, "price_signal"].sum(),
        "scenario_days": counts,
        "cells": cells.to_dict("records"),
        "independent_reference": False,
        "false_alarm_rate": None,
    }


def policy_score(rows):
    """One vote per cluster, all eligible securities at first checkpoint. No pass for zero support."""
    answered = rows.status.ne("Abstain")
    known = answered & rows.net.notna() & rows.p_net_excess.notna()
    loss = (rows.p_net_excess - rows.net.gt(0).astype(int)) ** 2
    return {
        "events": rows.cluster.nunique(),
        "rows": len(rows),
        "coverage": answered.groupby(rows.cluster).mean().mean() if len(rows) else None,
        "candidates": rows.status.eq("Candidate").sum(),
        "scored": known.sum(),
        "brier": loss[known].groupby(rows.loc[known, "cluster"]).mean().mean() if known.any() else None,
        "abstention_reasons": rows.loc[~answered, "reason"].value_counts().to_dict(),
        "status": "NO_SUPPORT" if not answered.any() else "DESCRIPTIVE_ONLY",
    }


def paired(returns, groups, c):
    n = len(set(groups))
    result = {
        "blocks": n,
        "mean": returns.mean() if len(returns) else None,
        "lower": None,
        "upper": None,
    }
    if n >= c.validation.min_independent_groups:
        draws = np.random.default_rng(c.seed).integers(0, n, (c.models.bootstrap_reps, n))
        sims = np.bincount(groups, returns)[draws].sum(axis=1) / np.bincount(groups)[draws].sum(axis=1)
        # Two predeclared comparisons, family-wise 95% intervals.
        result["lower"], result["upper"] = np.quantile(sims, [0.0125, 0.9875])
    return result


def audit_variants(pred, variants, x, y, m, c, portfolio, trades):
    from .portfolio import select, simulate

    primary = pred[pred.horizon == 1].copy()
    start, end = m.clock.bounds(c.splits.holdout)
    train_start, train_end = m.clock.bounds(c.splits.train)
    train = x[
        (x.checkpoint >= train_start) & (x.checkpoint < train_end) & (x.offset == 0)
    ].drop_duplicates("cluster")
    # New shape within a known type, defined independently of TF-IDF or model decisions.
    cut = train.groupby("family").market_vol.quantile(0.90)
    shape = np.where(
        ~primary.family.isin(train.family),
        "new_type",
        np.where(primary.market_vol > primary.family.map(cut), "shifted", "familiar"),
    )
    kind = pd.Series(shape, index=primary.key)
    labels = y[y.horizon == 1].set_index("key").net
    outcomes = {}
    books = []
    for name, df in {"original": primary, **variants}.items():
        if set(df.key) != set(primary.key) or df.key.duplicated().any():
            raise ValueError("Inconsistent policy population")
        first = df[df.offset == 0].copy()
        first["net"] = first.key.map(labels)
        first["kind"] = first.key.map(kind)
        outcomes[name] = {
            k: policy_score(first[first.kind == k]) for k in ("familiar", "shifted", "new_type")
        }
        if name == "original":
            continue
        orders = {day: select(g, "M6", c.policy, None) for day, g in df.groupby("entry")}
        book, _ = simulate(m, c, orders, name, c.policy.one_way_cost_bps)
        books.append(book)
    bps = c.policy.one_way_cost_bps
    base = portfolio[portfolio.bps.eq(bps)]
    bounds = (
        primary[(primary.entry >= start) & (primary.entry < end - 1)]
        .groupby("cluster")
        .agg(a=("entry", "min"), b=("exit", "max"))
    )
    codes = {
        i: k
        for (_, r), k in zip(bounds.iterrows(), blocks(list(zip(bounds.a, bounds.b))))
        for i in range(int(r.a), int(r.b))
    }
    idx = sorted(i for i in primary.entry.unique() if i in codes and i < end - 1)
    _, groups = np.unique([codes[i] for i in idx], return_inverse=True)

    def cohort(name):
        fees = (
            trades[(trades.model == name) & (trades.bps == bps) & (trades.side == "buy")]
            .groupby("session")
            .fee.sum()
            if len(trades)
            else {}
        )
        nav = base[base.model == name].set_index("session").nav
        return np.array(
            [(nav.at[i + 1] + fees.get(i + 1, 0)) / (nav.at[i] + fees.get(i, 0)) - 1 for i in idx]
        )

    delta = cohort("M6")
    comparisons = {
        "cash": paired(delta, groups, c),
        "always_rank": paired(delta - cohort("M6Rank"), groups, c),
    }
    return {
        "by_type": outcomes,
        "paired": comparisons,
        "extra_returns": {
            str(b.model.iloc[0]): b.nav.iloc[-1] / c.policy.initial_cash - 1 for b in books
        },
        "verdict": "SIMULATED_ONLY" if c.mode == "fixture" else "NEEDS_INDEPENDENT_REFERENCE",
    }
