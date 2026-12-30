"""S7 execution simulator (CLAUDE.md §10): fractional shares, no leverage, no shorts.

Day 0 is the first decision date T0 (all cash, NAV 1 at its close). A rebalance decided at day k
trades at the open of day k+1. Each day: cash accrues DTB3(t-1)/252; terminated names exit at
adj_close(last day) * (1 + haircut) on their first missing day; trades happen at the open; names
without an open keep their position (valued at the last close) and trade at their next open.
With retry_unfunded, a buy scaled down because a sale has no open waits for the sale. A new target cancels old orders.
NAV is tracked twice (P&L flow and mark-to-market) and the run stops if they disagree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_CORRUPT_FOR_TEST = False  # tests flip this to prove the identity check fires


class AccountingError(Exception):
    pass


@dataclass
class SimInputs:
    dates: pd.DatetimeIndex
    ids: list
    adj_open: np.ndarray     # D x N, NaN = no open
    adj_close: np.ndarray    # D x N, NaN = no close
    cash_rate: np.ndarray    # D, annual decimal
    exit_idx: np.ndarray     # N, day index of forced exit (-1 = none)
    exit_price: np.ndarray   # N, adj_close on the last priced day


@dataclass
class SimResult:
    nav: pd.Series
    cash: pd.Series
    shares: pd.DataFrame
    turnover: pd.Series
    fills: pd.DataFrame
    costs_total: float


def simulate(inp: SimInputs, rebalances: dict, cost_bps: float, haircut: float, tol: float = 1e-8,
             *, retry_unfunded: bool = False) -> SimResult:
    D, N = inp.adj_close.shape
    bps = cost_bps / 1e4
    shares = np.zeros(N)
    cash = 1.0
    mark = np.full(N, np.nan)        # last valuation price per name
    nav_flow = 1.0
    navs, cashs, share_rows = np.empty(D), np.empty(D), np.zeros((D, N))
    turnover, fills, costs_total = {}, [], 0.0
    pending: dict[int, float] = {}
    buy_only: set[int] = set()
    unfunded: dict[int, float] = {}  # buy-only targets awaiting cash from delayed sales
    navs[0], cashs[0] = 1.0, 1.0

    def held_value(px):
        # sum over held names only (in id order), so unused id columns cannot change the rounding
        m = shares != 0
        return float((shares[m] * px[m]).sum())

    def held_sum(mask, delta):
        return float((shares[mask] * delta[mask]).sum())

    for i in range(1, D):
        # 1. cash interest
        interest = cash * inp.cash_rate[i - 1] / 252.0
        cash += interest
        nav_flow += interest
        # 2. forced exits of terminated names
        for j in np.where((inp.exit_idx == i) & (shares != 0))[0]:
            px = inp.exit_price[j] * (1.0 + haircut)
            proceeds = shares[j] * px
            c = bps * abs(proceeds)
            nav_flow += shares[j] * (px - mark[j]) - c
            cash += proceeds - c
            costs_total += c
            fills.append((inp.dates[i], inp.ids[j], "exit", -proceeds, px, c))
            shares[j] = 0.0
            pending.pop(j, None)
            unfunded.pop(j, None)
            buy_only.discard(j)
        # 3. trades at the open
        opn = inp.adj_open[i]
        tradable = np.isfinite(opn)
        px_open = np.where(tradable, opn, mark)
        held = shares != 0
        nav_flow += held_sum(held, px_open - mark)
        mark = np.where(held, px_open, mark)
        target = rebalances.get(i - 1)
        if target is not None:
            pending = {}
            unfunded.clear()
            buy_only.clear()
            nav_open = held_value(px_open) + cash
            w_drift = np.where(held, shares * px_open, 0.0) / nav_open
            turnover[inp.dates[i - 1]] = 0.5 * float(np.abs(target - w_drift).sum())
            goal = {j: float(target[j]) for j in range(N) if target[j] != 0 or shares[j] != 0}
        elif pending:
            goal = dict(pending)
            pending = {}
        else:
            goal = {}
        if goal:
            nav_open = held_value(px_open) + cash
            sells, buys = [], []
            for j, w in goal.items():
                if not tradable[j]:
                    pending[j] = w
                    continue
                delta = w * nav_open - shares[j] * opn[j]
                if j in buy_only:
                    buy_only.discard(j)
                    if delta <= 0:
                        continue
                (sells if delta < 0 else buys).append((j, delta))
            # Never turn a partially filled buy into a sell after a price rise.
            if sells and unfunded:
                for j, w in unfunded.items():
                    if not tradable[j]:
                        pending[j] = w
                        buy_only.add(j)
                    else:
                        gap = w * nav_open - shares[j] * opn[j]
                        if gap > 0:
                            buys.append((j, gap))
                            goal[j] = w
                unfunded.clear()
            delayed_sale = any(j not in buy_only and shares[j] * mark[j] > w * nav_open for j, w in pending.items())
            if not delayed_sale:
                unfunded.clear()
            for j, delta in sells:
                c = bps * abs(delta)
                cash += -delta - c
                nav_flow -= c
                costs_total += c
                shares[j] += delta / opn[j]
                fills.append((inp.dates[i], inp.ids[j], "sell", delta, opn[j], c))
            need = sum(d * (1 + bps) for _, d in buys if d > 0)
            scale = 1.0 if need <= cash or need == 0 else max(cash, 0.0) / need
            for j, delta in buys:
                if delta <= 0:
                    continue
                if retry_unfunded and scale < 1 and delayed_sale:
                    unfunded[j] = goal[j]
                amt = delta * scale
                if retry_unfunded and amt <= 0:
                    continue
                c = bps * amt
                cash -= amt + c
                nav_flow -= c
                costs_total += c
                shares[j] += amt / opn[j]
                mark[j] = opn[j]
                fills.append((inp.dates[i], inp.ids[j], "buy", amt, opn[j], c))
        # 4. close
        close = inp.adj_close[i]
        held = shares != 0
        new_mark = np.where(np.isfinite(close), close, mark)
        nav_flow += held_sum(held, new_mark - mark)
        mark = np.where(held, new_mark, np.where(np.isfinite(close), close, mark))
        nav = held_value(mark) + cash
        if _CORRUPT_FOR_TEST:
            nav += 1e-3
        if abs(nav - nav_flow) > tol * max(1.0, abs(nav)) or cash < -tol or (shares < -tol).any():
            raise AccountingError(f"{inp.dates[i].date()}: NAV {nav:.12f} vs flow {nav_flow:.12f}, cash {cash:.3g}")
        navs[i], cashs[i], share_rows[i] = nav, cash, shares
    idx = inp.dates
    return SimResult(
        nav=pd.Series(navs, index=idx, name="nav"),
        cash=pd.Series(cashs, index=idx, name="cash"),
        shares=pd.DataFrame(share_rows, index=idx, columns=inp.ids),
        turnover=pd.Series(turnover, name="turnover", dtype=float),
        fills=pd.DataFrame(fills, columns=["date", "id", "side", "notional", "price", "cost"]),
        costs_total=costs_total,
    )
