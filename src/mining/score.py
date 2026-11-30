"""E5 candidate scoring on one period (design §5.3).

A formula is computed at every decision date T through PITView, restricted to members priced at T.
A month counts only when at least `universe.min_eligible` names have a finite value and the values are
not all equal (a constant cross-section cannot rank anything). Per month: Rank IC against the forward
return, Q1..Q5 means (quintiles() as for MOM/LV), the Q5 names as an equal-weight sleeve. The sleeve is
run through the existing simulator at the base cost and haircut; "active" is its monthly net return
minus the EW benchmark's gross monthly return (the same EW universe as the backtest: MOM- or
LV-eligible members). Its monthly Sharpe is the statistic used for the ledger and the DSR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.engine import _eq, _rebalances, decision_dates, sim_inputs
from src.eval.robust import nw_t, sharpe
from src.eval.univariate import forward_returns, ic_summary, spearman_ic
from src.execution import simulate
from src.mining.evaluate import causality_ok, factor_at, restatement_ok
from src.signals import quintiles, score_month


@dataclass
class ScoreContext:
    md: object
    cfg: object
    period: str
    ts: list
    t_end: pd.Timestamp
    members: dict          # T -> list of member ids
    base: dict             # T -> score_month frame (index id): priced, mom, lv, eligibility
    fwd: dict              # T -> forward return Series over the members
    inp: object            # SimInputs over every member id of the period
    ew_monthly: np.ndarray
    rate_monthly: np.ndarray


def _monthly(nav: pd.Series, pts: list) -> np.ndarray:
    v = nav.loc[pts].to_numpy(float)
    return v[1:] / v[:-1] - 1.0


def build_context(md, cfg, period: str = "train") -> ScoreContext:
    """Everything that does not depend on the formula, computed once per command."""
    ts, t_end = decision_dates(md, cfg, period)
    hb = cfg.data.delist_haircut.base
    members, base, fwd = {}, {}, {}
    for k, t in enumerate(ts):
        ids = md.members(t)
        members[t] = ids
        sc, _ = score_month(md.panel.view(t, allow_holdout=md.allow_holdout), ids, cfg)
        base[t] = sc
        t_next = ts[k + 1] if k + 1 < len(ts) else t_end
        fwd[t] = forward_returns(md.panel, ids, t, t_next, t_end, md.status, hb, allow_holdout=md.allow_holdout)
    all_ids = sorted({i for ids in members.values() for i in ids})
    inp = sim_inputs(md, all_ids, ts[0], t_end)
    ew_t = {t: _eq(base[t].index[base[t]["mom_eligible"] | base[t]["lv_eligible"]]) for t in ts}
    ew = simulate(inp, _rebalances(inp.dates, all_ids, ew_t), cost_bps=0.0, haircut=hb,
                  tol=cfg.gates.accounting_tol)
    pts = list(ts) + [t_end]
    rate = pd.Series(inp.cash_rate, index=inp.dates).reindex(pts).to_numpy(float)
    return ScoreContext(md=md, cfg=cfg, period=period, ts=list(ts), t_end=t_end, members=members, base=base,
                        fwd=fwd, inp=inp, ew_monthly=_monthly(ew.nav, pts), rate_monthly=rate[:-1] / 12)


def factor_values(ctx: ScoreContext, node) -> dict:
    """T -> formula values over the members priced at T (NaN elsewhere dropped)."""
    out = {}
    for t in ctx.ts:
        v = factor_at(ctx.md.panel.view(t, allow_holdout=ctx.md.allow_holdout), ctx.members[t], node)
        priced = ctx.base[t]["priced"].reindex(v.index).fillna(False).astype(bool)
        out[t] = v[priced & np.isfinite(v)]
    return out


def _usable(v: pd.Series, min_n: int) -> bool:
    return len(v) >= min_n and v.nunique() >= 2


def score_candidate(ctx: ScoreContext, node, seed: int, others: dict | None = None,
                    values: dict | None = None) -> dict:
    """Score one formula. `others` maps a name to the T -> values dict of an earlier G5 passer."""
    cfg = ctx.cfg
    lag = cfg.evaluation.nw_lag
    min_n = cfg.universe.min_eligible
    hb = cfg.data.delist_haircut.base
    vals = values if values is not None else factor_values(ctx, node)
    others = others or {}
    rows, targets = [], {}
    for t in ctx.ts:
        v, n_mem = vals[t], max(1, len(ctx.members[t]))
        row = {"date": t, "coverage": (len(v) / n_mem) if v.nunique() >= 2 else 0.0, "n": int(len(v)),
               "ic": np.nan, "q5_q1": np.nan, **{f"Q{k}": np.nan for k in range(1, 6)},
               "corr_mom": np.nan, "corr_lv": np.nan, **{f"corr_{o}": np.nan for o in others}}
        if _usable(v, min_n):
            r = ctx.fwd[t]
            row["ic"] = spearman_ic(v, r)
            q = quintiles(v)
            rr = r.reindex(q.index)
            for k in range(1, 6):
                x = rr[q == k].dropna()
                row[f"Q{k}"] = float(x.mean()) if len(x) else np.nan
            row["q5_q1"] = row["Q5"] - row["Q1"]
            targets[t] = _eq(sorted(q.index[q == 5]))
            b = ctx.base[t]
            for f in ("mom", "lv"):
                row[f"corr_{f}"] = spearman_ic(v, b.loc[b[f"{f}_eligible"], f])
            for o, ov in others.items():
                row[f"corr_{o}"] = spearman_ic(v, ov[t])
        else:
            targets[t] = pd.Series(dtype=float)   # month skipped: the sleeve holds cash
        rows.append(row)
    series = pd.DataFrame(rows)

    pts = list(ctx.ts) + [ctx.t_end]
    reb = _rebalances(ctx.inp.dates, ctx.inp.ids, targets)
    net = simulate(ctx.inp, reb, cost_bps=float(cfg.costs_bps.base), haircut=hb, tol=cfg.gates.accounting_tol)
    gross = simulate(ctx.inp, reb, cost_bps=0.0, haircut=hb, tol=cfg.gates.accounting_tol)
    active = _monthly(net.nav, pts) - ctx.ew_monthly
    active_gross = _monthly(gross.nav, pts) - ctx.ew_monthly
    if not any(len(w) for w in targets.values()):
        # never invested: no strategy to measure, so no Sharpe (the trial still counts in the DSR's N)
        active = np.full(len(active), np.nan)
        active_gross = np.full(len(active_gross), np.nan)
    series["active"] = active
    series["active_gross"] = active_gross
    to = net.turnover.reindex([t for t in ctx.ts if len(targets[t])]).dropna()   # keyed by decision date T

    def _mean(col):
        x = series[col].dropna()
        return float(x.mean()) if len(x) else float("nan")

    return {
        "ic": ic_summary(series["ic"], lag),
        "quintiles": {f"Q{k}": _mean(f"Q{k}") for k in range(1, 6)},
        "q5_q1": {"mean": _mean("q5_q1"), "nw_t": nw_t(series["q5_q1"].values, lag),
                  "n": int(series["q5_q1"].notna().sum())},
        "active": {"sharpe_m": sharpe(active), "gross_sharpe_m": sharpe(active_gross),
                   "mean": float(np.nanmean(active)) if np.isfinite(active).any() else float("nan"),
                   "n": int(np.isfinite(active).sum())},
        "corr": {"mom": _mean("corr_mom"), "lv": _mean("corr_lv"), **{o: _mean(f"corr_{o}") for o in others}},
        "coverage": float(series["coverage"].mean()),
        "turnover": float(to.mean()) if len(to) else float("nan"),
        "causality": bool(causality_ok(ctx.md.panel, node, ctx.members, ctx.ts, cfg.mining.causality_checks, seed)
                          and restatement_ok(ctx.md.panel, node, ctx.members, ctx.ts,
                                             cfg.mining.causality_checks, seed)),
        "series": series,
    }
