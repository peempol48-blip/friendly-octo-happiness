"""Split descriptive and executable outcomes from frozen as-of features."""

import numpy as np
import pandas as pd

from .market import exposure, graph_asof
from .study import regime


def clusters(m, c):
    d = m.tables["events"].sort_values(["available_at", "event_id"]).copy()
    d["day"], d["q"] = zip(*(m.clock.align(r.event_time, r.available_at) for r in d.itertuples()))
    a, b = m.clock.bounds((c.splits.train[0], c.splits.holdout[1]))
    first = d.drop_duplicates("event_cluster_id")
    return d, list(first[(first.q >= a) & (first.q < b) & (first.day >= 121)].itertuples())


def snapshot(m, updates, ev, q, offset):
    instant = m.clock.checks[q]
    available = updates[updates.available_at <= instant]
    row = available.iloc[-1]
    news = m.tables["news_versions"]
    keys = str(row.evidence_ids).split("|")
    news = news[news.news_id.isin(keys) & news.available_at.le(instant)].sort_values(
        ["available_at", "version_id"]
    )
    if news.empty:
        raise ValueError("No time-valid source")
    title = " ".join(news.drop_duplicates("news_id", keep="last").headline.fillna("").astype(str))
    graph = graph_asof(m.tables["edges"], instant)
    members = m.universe(q)
    latest = max(m.last_publication(q), row.available_at, news.available_at.max())
    r = m.ret[q]
    pre = ev.day - 1
    # A prior close may be published several minutes after the bell.
    if m.clock.checks[pre] >= ev.event_time:
        pre -= 1
    by_sector = {}
    for j, sector in members.items():
        by_sector.setdefault(sector, []).append(j)
    for sector, js in by_sector.items():
        observed = [k for k in js if np.isfinite(r[k])]
        breadth = np.mean(r[observed] > 0) if observed else np.nan
        strength = np.mean(r[observed]) - r[-1] if observed else np.nan
        for j in js:
            stock = m.ids[j]
            comp, supplier, customer, edge = exposure(graph, row.primary_security_id, stock)
            sign = row.direction * row.severity
            own = int(pd.notna(row.primary_security_id) and stock == row.primary_security_id)
            yield {
                "cluster": ev.event_cluster_id,
                "event_id": row.event_id,
                "security_id": stock,
                "sector": sector,
                "decision_at": instant,
                "max_input_available_at": latest,
                "checkpoint": q,
                "offset": offset,
                "day": ev.day,
                "family": row.event_family,
                "scope": row.scope,
                "headline": title,
                "evidence_ids": row.evidence_ids,
                "edge_ids": edge,
                "own": own,
                "pre5": m.mom5[pre, j],
                "pre20": m.mom20[pre, j],
                "mom20": m.mom20[q, j],
                "vol": m.vol[q, j],
                "market": m.mom20[q, -1],
                "market_vol": m.vol[q, -1],
                "drawdown": m.dd[q],
                "regime": regime(m.mom20[q, -1]),
                "direction": row.direction,
                "severity": row.severity,
                "surprise": row.surprise,
                "revenue": row.revenue_exposure,
                "signed_own": own * sign,
                "regime_event": sign * regime(m.mom20[q, -1]),
                "competitor": comp,
                "supplier": supplier,
                "customer": customer,
                "substitution": -sign * comp if row.event_family == "competition" else 0.0,
                "initial_substitution": -sign * comp
                if row.event_family == "competition" and offset == 0
                else 0.0,
                "contagion": sign * comp,
                "supply_effect": sign * supplier,
                "client_effect": sign * customer,
                "relative": r[j] - r[-1],
                "rvol": m.rv[q, j],
                "breadth": breadth,
                "sector_strength": strength,
                "sector_observed": len(observed),
                "sector_size": len(js),
                "valid_input": bool(
                    np.isfinite([r[j], m.mom20[q, j], m.vol[q, j], m.mom20[q, -1]]).all()
                    and m.volume[q, j] > 0
                ),
            }


def build_features(m, c, updates, events):
    rows = []
    for ev in events:
        group = updates[updates.event_cluster_id == ev.event_cluster_id]
        for offset in c.event.checkpoint_offsets_sessions:
            q = ev.q + offset
            if q < m.clock.bounds(c.splits.holdout)[1]:
                rows.extend(snapshot(m, group, ev, q, offset))
    x = pd.DataFrame(rows)
    x["key"] = x.cluster.astype(str) + "@" + x.checkpoint.astype(str) + "/" + x.security_id
    if x.key.duplicated().any():
        raise ValueError("duplicate event snapshot")
    return x


def build_labels(x, m, c, events):
    clock = m.clock
    early = {
        e.event_cluster_id: clock.responsive(e.available_at, e.precision_flag == "exact") for e in events
    }
    results = []
    cost = 2 * c.policy.one_way_cost_bps / 1e4
    limit = clock.bounds(c.splits.holdout)[1]
    for row in x.itertuples():
        j = m.loc[row.security_id]
        ent = clock.entry(row.decision_at)
        alt = early[row.cluster]
        for h in c.event.horizons_sessions:
            end = ent + h
            raw = m.forward(j, ent, end) if end < limit else np.nan
            bench = m.forward(-1, ent, end) if end < limit else np.nan
            valid = np.isfinite(raw + bench)
            fast = m.forward(j, alt, end) if alt is not None and alt <= ent and end < limit else np.nan
            results.append(
                {
                    "key": row.key,
                    "cluster": row.cluster,
                    "security_id": row.security_id,
                    "decision_at": row.decision_at,
                    "horizon": h,
                    "entry": ent,
                    "exit": end,
                    "entry_at": clock.opens[ent] if ent < len(clock.opens) else pd.NaT,
                    "exit_at": clock.opens[end] if end < len(clock.opens) else pd.NaT,
                    "label_available_at": clock.checks[end] if valid else pd.NaT,
                    "total_return": raw,
                    "benchmark_return": bench,
                    "excess": raw - bench,
                    "net": raw - bench - cost,
                    "cost": cost,
                    "available_session": end if valid else np.nan,
                    "quality": "ok" if valid else "incomplete",
                    "total_impact": m.from_reference(j, row.day, end) if valid else np.nan,
                    "missed_reaction": m.from_reference(j, row.day, ent) if ent < limit else np.nan,
                    "remaining": raw,
                    "responsive_entry": clock.opens[alt]
                    if alt is not None and alt < len(clock.opens)
                    else pd.NaT,
                    "responsive_to_same_exit": fast,
                    "opportunity_decay": fast - raw,
                }
            )
    return pd.DataFrame(results)


def rotation_evidence(m, x, impacts):
    r = x[
        [
            "key",
            "cluster",
            "security_id",
            "sector",
            "decision_at",
            "relative",
            "rvol",
            "breadth",
            "sector_strength",
            "sector_observed",
            "sector_size",
        ]
    ].copy()
    r["type"] = "inferred_rotation"
    r["source"] = "daily OHLCV"
    r["observed_fund_flow"] = np.nan
    r["order_flow_pressure"] = np.nan
    if "flow_observations" in m.tables:
        flows = m.tables["flow_observations"].sort_values("available_at")
        for (sid, kind), g in flows.groupby(["security_or_fund_id", "measure_type"]):
            mask = r.security_id == sid
            if not mask.any():
                continue
            if g[["scope", "units"]].drop_duplicates().shape[0] > 1:
                raise ValueError("mixed flow units or scope")
            matched = pd.merge_asof(
                r.loc[mask, ["key", "decision_at"]].sort_values("decision_at"),
                g,
                left_on="decision_at",
                right_on="available_at",
            ).set_index("key")
            for col in ["value", "scope", "units", "source", "available_at"]:
                r.loc[mask, kind if col == "value" else kind + "_" + col] = r.loc[mask, "key"].map(
                    matched[col]
                )
    return r
