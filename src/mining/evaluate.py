"""E5 evaluator: compute a formula's value for each member at T, reading history only through PITView.

Each node is computed on a (days x members) frame that ends at T; the result is the last row. Time-series
operators use pandas rolling windows (min_periods = ceil(0.8 n)), cross-sectional operators work per day
across the members at T. Infinite values become NaN.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.mining.dsl import Node, complexity

TS_REDUCERS = {"ts_mean": "mean", "ts_std": "std", "ts_min": "min", "ts_max": "max", "ts_sum": "sum"}


def _tail(view, field: str, n: int, ids) -> pd.DataFrame:
    return view.tail(field, n, ids=ids)


def fields_used(node: Node) -> set[str]:
    out = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n.op == "field":
            out.add(n.value)
        stack.extend(n.args)
    return out


def _clean(x):
    if isinstance(x, pd.DataFrame):
        return x.replace([np.inf, -np.inf], np.nan)
    return x


def _minp(n: int) -> int:
    return max(1, math.ceil(0.8 * n))


def _eval(node: Node, data: dict):
    op = node.op
    if op == "field":
        return data[node.value]
    if op == "const":
        return float(node.value)
    a = [_eval(x, data) for x in node.args]
    if op == "add":
        return a[0] + a[1]
    if op == "sub":
        return a[0] - a[1]
    if op == "mul":
        return a[0] * a[1]
    if op == "div":
        return _clean(a[0] / a[1])
    if op == "neg":
        return -a[0]
    if op == "abs":
        return np.abs(a[0])
    if op == "sign":
        return np.sign(a[0])
    if op == "log":
        x = a[0]
        return np.log(x.where(x > 0)) if isinstance(x, pd.DataFrame) else (math.log(x) if x > 0 else np.nan)
    if op in ("delay", "delta"):
        n = int(node.args[1].value)
        lagged = a[0].shift(n)
        return lagged if op == "delay" else a[0] - lagged
    if op in TS_REDUCERS:
        n = int(node.args[1].value)
        return getattr(a[0].rolling(n, min_periods=_minp(n)), TS_REDUCERS[op])()
    if op == "ts_rank":
        n = int(node.args[1].value)
        return a[0].rolling(n, min_periods=_minp(n)).rank(pct=True, method="max")
    if op == "ts_zscore":
        n = int(node.args[1].value)
        r = a[0].rolling(n, min_periods=_minp(n))
        return _clean((a[0] - r.mean()) / r.std())
    if op == "ts_corr":
        n = int(node.args[2].value)
        return _clean(a[0].rolling(n, min_periods=_minp(n)).corr(a[1]))
    if op == "rank":
        return a[0].rank(axis=1, pct=True)
    if op == "zscore":
        x = a[0]
        return _clean(x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0))
    if op == "winsor":
        x, p = a[0], float(node.args[1].value)
        return x.clip(lower=x.quantile(p, axis=1), upper=x.quantile(1 - p, axis=1), axis=0)
    raise ValueError(f"unknown op {op}")


def factor_at(view, ids, node: Node) -> pd.Series:
    """Formula value at view.as_of for each id (NaN where undefined)."""
    ids = list(ids)
    hist = complexity(node)["history"]
    data = {}
    for f in fields_used(node):
        if f == "ret":
            px = _tail(view, "adj_close", hist, ids)
            data["ret"] = px / px.shift(1) - 1.0
        else:
            data[f] = _tail(view, f, hist, ids)
    out = _eval(node, data)
    if not isinstance(out, pd.DataFrame) or len(out) == 0:
        return pd.Series(np.nan, index=ids, dtype="float64")
    last = out.iloc[-1].reindex(ids).astype("float64")
    return last.replace([np.inf, -np.inf], np.nan)


def _corrupted_panel(panel, fields: set[str], t, rng):
    """A shallow copy of `panel` whose wide frames for `fields` are randomly rescaled after t."""
    from src.pit import Panel

    p = Panel.__new__(Panel)
    p.holdout_start = panel.holdout_start
    p.allow_holdout = panel.allow_holdout
    p._long = panel._long
    p.dates = panel.dates
    p.ids = panel.ids
    p._wide = {}
    for f in fields:
        w = panel.wide(f).copy()
        after = w.index > t
        w.loc[after] = w.loc[after].to_numpy() * rng.uniform(0.5, 1.5, size=(int(after.sum()), w.shape[1]))
        p._wide[f] = w
    return p


def causality_ok(panel, node: Node, ids_by_t: dict, ts: list, n: int, seed: int) -> bool:
    """Recompute at n random dates after scrambling all data after each date: values must not change."""
    if not ts:
        return True
    rng = np.random.default_rng(seed)
    picks = sorted(rng.choice(len(ts), size=min(n, len(ts)), replace=False))
    fields = {"adj_close" if f == "ret" else f for f in fields_used(node)}
    for k in picks:
        t = ts[int(k)]
        ids = ids_by_t[t]
        before = factor_at(panel.view(t), ids, node)
        after = factor_at(_corrupted_panel(panel, fields, t, rng).view(t), ids, node)
        if not np.array_equal(before.to_numpy(), after.to_numpy(), equal_nan=True):
            return False
    return True


PRICE_FIELDS = ("adj_close", "adj_open", "adj_high", "adj_low")


def _rescaled_panel(panel, fields: set[str], rng):
    """A shallow copy of `panel` in which every stock's whole price history is multiplied by one power of two
    and its whole volume history by another (what a later split or dividend does to back-adjusted data)."""
    from src.pit import Panel

    p = Panel.__new__(Panel)
    p.holdout_start = panel.holdout_start
    p.allow_holdout = panel.allow_holdout
    p._long = panel._long
    p.dates = panel.dates
    p.ids = panel.ids
    p._wide = {}
    n_ids = len(panel.ids)
    kp, kv = rng.integers(-3, 4, size=n_ids), rng.integers(-3, 4, size=n_ids)
    for k in (kp, kv):
        if n_ids > 1 and (k == k[0]).all():
            k[0] = k[0] + 1 if k[0] < 3 else k[0] - 1      # one common factor would hide a cross-sectional leak
    for f in fields:
        scale = 2.0 ** (kv if f == "volume" else kp)
        p._wide[f] = panel.wide(f) * scale[None, :]
    return p


def restatement_ok(panel, node: Node, ids_by_t: dict, ts: list, n: int, seed: int) -> bool:
    """Values at T must not change when each stock's whole price and volume history is rescaled by per-stock
    constants (prereg Addendum E5, "Causality check, extended"). Back-adjusted prices and volumes dated T
    already contain every later split and dividend, so a formula whose value depends on the level of a
    series ranks stocks partly by their future corporate actions. Checked at n seeded dates."""
    if not ts:
        return True
    rng = np.random.default_rng(seed)
    picks = sorted(rng.choice(len(ts), size=min(n, len(ts)), replace=False))
    fields = {"adj_close" if f == "ret" else f for f in fields_used(node)}
    for k in picks:
        t = ts[int(k)]
        ids = ids_by_t[t]
        before = factor_at(panel.view(t), ids, node).to_numpy()
        after = factor_at(_rescaled_panel(panel, fields, rng).view(t), ids, node).to_numpy()
        if not np.array_equal(np.isnan(before), np.isnan(after)):
            return False
        ok = ~np.isnan(before)
        if not np.allclose(after[ok], before[ok], rtol=1e-9, atol=0.0):
            return False
    return True
