"""Descriptive daily development diagnostic only. Do not feed outcomes into any policy."""

import numpy as np
import pandas as pd


def leader_path(source, result, trends):
    close, opened = source.adj_close, source.adj_open
    nav = result.nav.to_numpy()
    held = result.shares.to_numpy()
    records = []
    for i in range(1, len(nav)):
        ids = np.flatnonzero(held[i - 1] > 1e-10)
        record = {
            "date": source.dates[i],
            "quarter": source.dates[i].quarter,
            "trend": trends[i],
            "holdings": len(ids),
            "portfolio_net": nav[i] / nav[i - 1] - 1,
            "status": "no_basket",
            "leader": None,
            "weight": np.nan,
            "leader_return": np.nan,
            "peer_breadth": np.nan,
            "gap_next": np.nan,
            "next_open_to_open": np.nan,
        }
        records.append(record)
        if len(ids) < 2:
            continue
        if not np.isfinite(close[i - 1 : i + 1, ids]).all() or (close[i - 1 : i + 1, ids] <= 0).any():
            record["status"] = "missing_price"
            continue
        amounts = held[i - 1, ids] * close[i - 1, ids]
        winner = amounts.argmax()
        j = ids[winner]
        returns = close[i, ids] / close[i - 1, ids] - 1
        breadth = (np.delete(returns, winner) > 0).mean()
        rotation = returns[winner] <= -0.02 and breadth > 0.5
        record.update(
            status="rotation" if rotation else "other",
            leader=source.ids[j],
            weight=amounts[winner] / nav[i - 1],
            leader_return=returns[winner],
            peer_breadth=breadth,
        )
        # Outcomes only, never part of the detection rule. Do not fill across missing opens.
        if i + 1 < len(nav) and np.isfinite(opened[i + 1, j]) and opened[i + 1, j] > 0:
            record["gap_next"] = opened[i + 1, j] / close[i, j] - 1
            if i + 2 < len(nav) and np.isfinite(opened[i + 2, j]) and opened[i + 2, j] > 0:
                record["next_open_to_open"] = opened[i + 2, j] / opened[i + 1, j] - 1
    return pd.DataFrame(records)
