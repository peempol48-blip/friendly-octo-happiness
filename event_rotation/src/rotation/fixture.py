"""Artificial market. Seeded news is drawn before shocks. Never used by research."""

import numpy as np
import pandas as pd


def generate(cfg, clock):
    rng = np.random.default_rng(cfg.seed)
    f = cfg.fixture
    n = f.securities
    ids = [f"SIM{i:02d}" for i in range(n)]
    start, end = clock.bounds((f.start, f.end))
    if start != 0:
        raise ValueError("Need full prior-year warmup")
    op, cl = clock.opens[:end], clock.closes[:end]
    base = op[0] - pd.Timedelta(days=2)
    until = op[-1] + pd.Timedelta(days=20)
    names = ids + ["SPY"]
    sec = pd.DataFrame(
        {
            "security_id": names,
            "ticker": names,
            "ticker_valid_from": base,
            "ticker_valid_to": until,
            "exchange": "XNYS",
            "available_at": base,
        }
    )
    membership = pd.DataFrame(
        {"security_id": ids, "effective_from": base, "effective_to": until, "available_at": base}
    )
    sector = pd.DataFrame(
        {
            "security_id": ids,
            "sector": [f"Group {i % f.sectors + 1}" for i in range(n)],
            "valid_from": base,
            "valid_to": until,
            "available_at": base,
        }
    )
    graph = []
    for i, s in enumerate(ids):
        for j, typ, w in [(1, "competitor", 1.0), (2, "supplier", 0.7), (3, "customer", 0.4)]:
            t = op[end - 350] if i == 0 and j == 2 else base
            graph.append(
                {
                    "src_id": s,
                    "dst_id": ids[(i + j) % n],
                    "edge_type": typ,
                    "weight": w,
                    "valid_from": base,
                    "valid_to": until,
                    "available_at": t,
                    "evidence_id": f"G{i}-{j}",
                }
            )
    events, news = [], []
    shocks = np.zeros((end, n + 1))
    vol_mult = np.ones_like(shocks)
    dates = np.linspace(
        clock.bounds(cfg.splits.train)[0] + 2, end - 25, f.min_event_date_groups, dtype=int
    )
    for ix, i in enumerate(dates):
        k = int(rng.integers(n))
        fam = [
            "competition",
            "supply",
            "competition",
            "competition",
            "macro",
            "competition",
            "null",
            "competition",
            "guidance",
            "competition",
        ][ix % 10]
        if ix >= len(dates) - 5:
            fam = "unseen"
        sign = int(rng.choice([-1, 1]))
        when = [
            op[i] - pd.Timedelta(hours=1),
            cl[i] - pd.Timedelta(hours=2),
            cl[i] + pd.Timedelta(hours=1),
        ][ix % 3]
        if ix == 0:
            when = pd.Timestamp("2016-01-02T17:00Z")
        if ix == 1:
            when = pd.Timestamp("2016-01-18T14:00Z")
        if ix == 4:
            when = pd.Timestamp("2016-02-29T04:59:59.999999999Z")
        at = when + pd.Timedelta(minutes=2)
        day, q = clock.align(when, at)
        if fam not in ("null", "unseen", "macro"):
            shocks[day, k] += 0.025 * sign
            vol_mult[day, k] = 3.5
            shocks[day, (k + 1) % n] += 0.01 * sign * (-1 if fam == "competition" else 1)
            # Inject a delayed response only in the artificial economy.
            if fam == "competition":
                shocks[q + 1, (k + 1) % n] -= 0.055 * sign
            if fam == "supply":
                shocks[q + 1, (k + 2) % n] += 0.03 * sign
        if fam == "macro":
            shocks[day, :] += 0.012 * sign
        for u in range(2 if ix % 31 == 3 or ix % 37 == 6 else 1):
            update = u and ix % 31 == 3
            other = u and not update
            eid = f"E{ix:03d}" + ("-B" if other else "")
            stamp = when if not update else cl[q + 1] - pd.Timedelta(hours=1)
            avail = stamp + pd.Timedelta(minutes=2)
            key = f"N{ix}-{u}"
            primary = None if fam == "macro" else ids[(k + int(other)) % n]
            events.append(
                {
                    "event_id": key,
                    "event_cluster_id": eid,
                    "event_family": fam,
                    "primary_security_id": primary,
                    "event_time": stamp,
                    "available_at": avail,
                    "scheduled_flag": fam == "macro",
                    "entities": primary or "market",
                    "scope": "macro" if fam == "macro" else "firm",
                    "evidence_ids": key,
                    "extraction_version": "sim-v3",
                    "precision_flag": "date" if ix == 4 else "exact",
                    "direction": sign,
                    "severity": 1.0,
                    "surprise": np.nan,
                    "revenue_exposure": np.nan,
                }
            )
            news.append(
                {
                    "news_id": key,
                    "version_id": str(u),
                    "published_at": stamp,
                    "available_at": avail,
                    "ingested_at": avail,
                    "timestamp_precision": "date" if ix == 4 else "exact",
                    "headline": f"{fam} {'positive' if sign > 0 else 'negative'} {'revision' if update else 'release'}",
                    "body_or_excerpt": "Synthetic example",
                    "source_url": "synthetic://" + key,
                    "content_hash": key,
                }
            )
    news.append(news[0].copy())
    market = rng.normal(0.00015, 0.007, (end, 1))
    r = market + rng.normal(0, 0.008, shocks.shape) + shocks
    r[:, -1] = market[:, 0] + shocks[:, -1]
    closes = 100 * np.cumprod(1 + r, axis=0)
    opens = np.vstack([np.full(n + 1, 100), closes[:-1]]) * (1 + rng.normal(0, 0.002, shocks.shape))
    actions = []
    for i, j, split, div in [(310, 2, 2.0, 0.0), (600, 3, 1.0, 0.5)]:
        factor = (1 - div / closes[i - 1, j]) / split
        closes[i:, j] *= factor
        opens[i:, j] *= factor
        actions.append(
            {
                "security_id": ids[j],
                "type": "split" if split > 1 else "dividend",
                "effective_at": op[i],
                "available_at": cl[i - 2],
                "split_ratio": split,
                "dividend": div,
            }
        )
    volumes = (rng.lognormal(13, 0.28, shocks.shape) * vol_mult).astype(int)
    bars = pd.DataFrame(
        {
            "security_id": np.tile(names, end),
            "bar_start": op.repeat(n + 1),
            "bar_end": cl.repeat(n + 1),
            "available_at": (cl + pd.Timedelta(minutes=5)).repeat(n + 1),
            "open": opens.ravel(),
            "high": np.maximum(opens, closes).ravel() * 1.002,
            "low": np.minimum(opens, closes).ravel() * 0.998,
            "close": closes.ravel(),
            "volume": volumes.ravel(),
            "adjustment_basis": "raw",
        }
    )
    bars = bars.drop(index=dates[19] * (n + 1) + 7).reset_index(drop=True)
    tables = {
        "securities": sec,
        "membership": membership,
        "sectors": sector,
        "bars": bars,
        "corporate_actions": pd.DataFrame(actions),
        "news_versions": pd.DataFrame(news),
        "events": pd.DataFrame(events),
        "edges": pd.DataFrame(graph),
    }
    return {k: v.assign(source="SYNTHETIC") for k, v in tables.items()}
