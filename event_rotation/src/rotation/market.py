import networkx as nx
import numpy as np
import pandas as pd

from .data import asof


def graph_asof(edges, t):
    graph = nx.MultiDiGraph()
    for r in asof(edges, t, "valid_from", "valid_to").itertuples():
        graph.add_edge(r.src_id, r.dst_id, kind=r.edge_type, weight=r.weight, evidence=r.evidence_id)
    return graph


def exposure(graph, primary, stock):
    links = graph.get_edge_data(primary, stock, default={}).values() if pd.notna(primary) else []
    values = [
        max((x["weight"] for x in links if x["kind"] == k), default=np.nan)
        for k in ("competitor", "supplier", "customer")
    ]
    return (*values, "|".join(str(x["evidence"]) for x in links))


def total_return(prices, split, div, j, start, end):
    if start < 0 or end >= len(prices) or not np.isfinite(prices[[start, end], j]).all():
        return np.nan
    shares = 1.0
    cash = 0.0
    for i in range(start + 1, end + 1):
        shares *= split[i, j]
        cash += shares * div[i, j]
    return (shares * prices[end, j] + cash) / prices[start, j] - 1


class Market:
    def __init__(self, tables, clock):
        self.clock = clock
        self.tables = tables
        self.ids = sorted(set(tables["securities"].security_id) - {"SPY"}) + ["SPY"]
        self.loc = {v: i for i, v in enumerate(self.ids)}
        b = tables["bars"]
        shape = len(clock.days), len(self.ids)
        idx = clock.opens.get_indexer(b.bar_start), b.security_id.map(self.loc).values
        for col in ["open", "close", "volume"]:
            arr = np.full(shape, np.nan)
            arr[idx] = b[col]
            setattr(self, col, arr)
        self.split = np.ones(shape)
        self.div = np.zeros(shape)
        for r in tables["corporate_actions"].itertuples():
            i, j = clock.opens.get_loc(r.effective_at), self.loc[r.security_id]
            if r.type == "split":
                self.split[i, j] = r.split_ratio
            else:
                self.div[i, j] = r.dividend
        prev = np.roll(self.close, 1, axis=0)
        prev[0] = np.nan
        self.ret = (self.close + self.div) * self.split / prev - 1
        self.gap = (self.open + self.div) * self.split / prev - 1
        rets = pd.DataFrame(np.log1p(self.ret))
        for h in (5, 20):
            setattr(self, f"mom{h}", np.expm1(rets.rolling(h).sum().values))
        self.vol = pd.DataFrame(self.ret).rolling(20).std().values
        self.dd = self.close[:, -1] / pd.Series(self.close[:, -1]).rolling(60).max().values - 1
        v = pd.DataFrame(self.volume).shift(1).rolling(20).mean().values
        self.rv = self.volume / np.where(v > 0, v, np.nan)
        self._members = {}
        self._publication = b.groupby("bar_start").available_at.max().reindex(clock.opens).ffill()
        self.availability = {}
        for k in ("membership", "securities", "sectors", "edges", "corporate_actions"):
            self.availability[k] = pd.DatetimeIndex(tables[k].available_at).sort_values()

    def last_publication(self, i):
        times = [self._publication.iloc[i]]
        for arr in self.availability.values():
            n = arr.searchsorted(self.clock.checks[i], side="right")
            if n:
                times.append(arr[n - 1])
        return max(t for t in times if pd.notna(t))

    def universe(self, i):
        if i not in self._members:
            t = self.clock.checks[i]
            ids = set(asof(self.tables["membership"], t, "effective_from", "effective_to").security_id)
            ids &= set(
                asof(self.tables["securities"], t, "ticker_valid_from", "ticker_valid_to").security_id
            )
            secs = asof(self.tables["sectors"], t, "valid_from", "valid_to")
            self._members[i] = {
                self.loc[x.security_id]: x.sector
                for x in secs.itertuples()
                if x.security_id in ids and x.security_id != "SPY"
            }
        return self._members[i]

    def forward(self, j, start, end):
        if end >= len(self.open):
            return np.nan
        return total_return(self.open, self.split, self.div, j, start, end)

    def from_reference(self, j, day, end):
        if end >= len(self.open) or day < 1:
            return np.nan
        shares = 1.0
        cash = 0.0
        for i in range(day, end + 1):
            shares *= self.split[i, j]
            cash += shares * self.div[i, j]
        return (shares * self.open[end, j] + cash) / self.close[day - 1, j] - 1
