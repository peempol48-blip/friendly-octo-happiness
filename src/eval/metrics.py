"""Per-period evaluation (CLAUDE.md §11) -> metrics.json (validated by schemas/metrics.schema.json)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.robust import break_even, diff_means_test, dsr_for_series, nw_t, sharpe, sharpe_diff_test
from src.eval.univariate import forward_returns, ic_summary, quintile_table, spearman_ic
from src.weights import DYNAMIC

STATES = ("up_calm", "up_stress", "down_calm", "down_stress")


# ----------------------------------------------------------------------------- helpers
def clean(obj):
    """NaN/inf -> None, numpy scalars -> python, so metrics.json is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


def perf(monthly: pd.DataFrame, nav: pd.Series | None = None) -> dict:
    r = monthly["ret"].to_numpy(float)
    x = monthly["excess"].to_numpy(float)
    n = len(r)
    out = {"cagr": float(np.prod(1 + r) ** (12 / n) - 1) if n else float("nan"),
           "vol": float(np.std(r, ddof=1) * np.sqrt(12)) if n > 1 else float("nan"),
           "mean_excess_m": float(np.mean(x)) if n else float("nan"),
           "sharpe_m": sharpe(x)}
    out["sharpe_ann"] = out["sharpe_m"] * np.sqrt(12) if np.isfinite(out["sharpe_m"]) else float("nan")
    if nav is not None and len(nav):
        out["max_dd"] = float((nav / nav.cummax() - 1).min())
    else:
        w = np.cumprod(1 + r)
        out["max_dd"] = float((w / np.maximum.accumulate(w) - 1).min()) if n else float("nan")
    return out


def quarterly(monthly: pd.DataFrame) -> dict:
    q = monthly.assign(q=pd.DatetimeIndex(monthly["date"]).to_period("Q").astype(str))
    return {k: float(np.prod(1 + g["ret"].values) - 1) for k, g in q.groupby("q")}


def holding_ends(ts, t_end) -> dict:
    """Decision date T -> last day of its holding month (the next decision date, or the period end)."""
    return dict(zip(ts, [*ts[1:], t_end], strict=True))


def subperiod_decisions(ts, t_end, lo, hi) -> list:
    """Decision dates whose holding month ends inside [lo, hi]."""
    return [t for t, e in holding_ends(ts, t_end).items() if pd.Timestamp(lo) <= e <= pd.Timestamp(hi)]


# ----------------------------------------------------------------------------- evaluate
def evaluate(cfg, paths, md, core, port, period: str, methods: list, *, run_id: str, experiment: dict,
             parent_run_id: str, actor: str) -> tuple[dict, dict]:
    ts, t_end = core["ts"], core["t_end"]
    lag = cfg.evaluation.nw_lag
    bcfg = cfg.evaluation.bootstrap
    hc = cfg.data.delist_haircut
    tol = cfg.gates.accounting_tol
    scores = core["scores"]
    by_date = {d: g for d, g in scores.groupby("date")}
    states = core["states"].set_index("date")

    # ---- factor ranking metrics on forward returns ------------------------------------
    ic_rows, q_rows, sr_rows = [], [], []
    for k, t in enumerate(ts):
        t_next = ts[k + 1] if k + 1 < len(ts) else t_end
        g = by_date[t]
        elig = g[g["mom_eligible"] | g["lv_eligible"]]
        fwd = forward_returns(md.panel, elig["id"].tolist(), t, t_next, t_end, md.status, hc.base,
                              allow_holdout=md.allow_holdout)
        sr_rows.append(pd.DataFrame({"date": t, "id": fwd.index, "fwd_ret": fwd.to_numpy(float)}))
        ew = float(np.nanmean(fwd.values)) if len(fwd) else float("nan")
        for f in ("mom", "lv"):
            ef = g[g[f"{f}_eligible"]].set_index("id")
            ic = spearman_ic(ef[f], fwd) if len(ef) else float("nan")
            ic_rows.append({"date": t, "factor": f, "ic": ic, "n": int(len(ef))})
            qt = quintile_table(g, fwd, f) if len(ef) else {f"Q{i}": float("nan") for i in range(1, 6)}
            q_rows.append({"date": t, "factor": f, **qt, "q5_q1": qt["Q5"] - qt["Q1"], "ew": ew,
                           "q5_minus_ew": qt["Q5"] - ew, "state": states.loc[t, "state"],
                           "trend": states.loc[t, "trend"]})
    ic_df = pd.DataFrame(ic_rows)
    q_df = pd.DataFrame(q_rows)

    factors = {}
    for f in ("mom", "lv"):
        qi = q_df[q_df["factor"] == f]
        factors[f] = {
            "ic": ic_summary(ic_df.loc[ic_df["factor"] == f, "ic"], lag),
            "quintiles": {f"Q{i}": float(qi[f"Q{i}"].mean()) for i in range(1, 6)},
            "q5_q1": {"mean": float(qi["q5_q1"].mean()), "nw_t": nw_t(qi["q5_q1"].values, lag),
                      "n": int(qi["q5_q1"].notna().sum())},
            "q5_minus_ew": {"mean": float(qi["q5_minus_ew"].mean()), "nw_t": nw_t(qi["q5_minus_ew"].values, lag)},
            "skipped_months": int(core["skipped"][f].sum()),
        }

    # ---- state table ----------------------------------------------------------------
    smin, emin = cfg.gates.state_min_months, cfg.gates.state_min_episodes
    st_rows = []
    for f in ("mom", "lv"):
        qi = q_df[q_df["factor"] == f].set_index("date")
        for label, col, val, epcol in ([(s, "state", s, "episode_id") for s in STATES]
                                       + [("up", "trend", "up", "trend_episode_id"),
                                          ("down", "trend", "down", "trend_episode_id")]):
            dates = states.index[states[col] == val]
            v = qi.loc[qi.index.isin(dates), "q5_q1"].dropna()
            eps = states.loc[dates, epcol].nunique()
            st_rows.append({"factor": f, "state": label, "mean": float(v.mean()) if len(v) else float("nan"),
                            "t": nw_t(v.values, lag), "months": int(len(v)), "episodes": int(eps),
                            "insufficient": bool(len(v) < smin or eps < emin)})
    state_table = pd.DataFrame(st_rows)

    qm = q_df[q_df["factor"] == "mom"].set_index("date")
    trend = states["trend"].reindex(qm.index)
    defined = trend.isin(["up", "down"]) & qm["q5_q1"].notna()
    pc = diff_means_test(qm.loc[defined, "q5_q1"].values, (trend[defined] == "up").values,
                         block=bcfg.block_months, n_boot=bcfg.n, seed=cfg.seed + 101)
    up_row = state_table[(state_table.factor == "mom") & (state_table.state == "up")].iloc[0]
    dn_row = state_table[(state_table.factor == "mom") & (state_table.state == "down")].iloc[0]
    primary = {"factor": "mom", "statistic": "mean(Up) - mean(Down) of Momentum Q5-Q1",
               "up_mean": pc["mean_true"], "down_mean": pc["mean_false"], "diff": pc["diff"],
               "p_one_sided": pc["p_one_sided"], "ci90": pc["ci90"], "n_boot": pc["n_boot"],
               "up_months": int(up_row["months"]), "down_months": int(dn_row["months"]),
               "up_episodes": int(up_row["episodes"]), "down_episodes": int(dn_row["episodes"]),
               "insufficient": bool(up_row["insufficient"] or dn_row["insufficient"])}

    # ---- methods ----------------------------------------------------------------------
    base_c = float(cfg.costs_bps.base)
    ew_monthly = port_monthly_ew(core, port)
    ew_perf = perf(ew_monthly)
    hurdle = ew_perf["sharpe_m"]
    w = core["w_mom"]
    held_end = {}
    st_idx = md.status.set_index("id")
    meth, net_x = {}, {}
    for m in methods:
        net_res = port.run(m, base_c, "base", hc.base, tol)
        gross_res = port.run(m, 0.0, "base", hc.base, tol)
        net_m, gross_m = port.monthly(net_res), port.monthly(gross_res)
        net_x[m] = net_m.set_index("date")["excess"]
        to = net_res.turnover
        costs = {}
        for c in cfg.costs_all():
            cm = port.monthly(port.run(m, c, "base", hc.base, tol))
            costs[str(int(c)) if float(c).is_integer() else str(c)] = {
                "net_sharpe_m": sharpe(cm["excess"].values), "cagr": perf(cm)["cagr"]}
        sm_ = port.monthly(port.run(m, base_c, "stress", hc.stress, tol))
        sp = perf(sm_)

        def f_cost(c, m=m):
            res = port.run(m, c, "base", hc.base, tol)
            return sharpe(port.monthly(res)["excess"].values)

        be, cens = break_even(f_cost, hurdle if np.isfinite(hurdle) else 0.0, cfg.costs_bps.break_even.lo,
                              cfg.costs_bps.break_even.hi, cfg.costs_bps.break_even.tol)
        sh = net_res.shares.iloc[-1]
        held = [i for i in sh.index[sh.abs() > 0]]
        held_end[m] = sum(1 for i in held if i in st_idx.index and st_idx.at[i, "status"] == "pending")
        gp, np_ = perf(gross_m, gross_res.nav), perf(net_m, net_res.nav)
        meth[m] = {
            "investable": not m.startswith("static_matched"),
            "label": m + (" (attribution benchmark, not investable)" if m.startswith("static_matched") else ""),
            "avg_w_mom": float(w[m].mean()),
            "net": np_, "gross": gp,
            "turnover_per_rebalance": float(to.mean()) if len(to) else float("nan"),
            "turnover_annual": float(to.mean() * 12) if len(to) else float("nan"),
            "cost_drag_annual": float((gross_m["ret"].mean() - net_m["ret"].mean()) * 12),
            "costs": costs,
            "stress_haircut": {"net_sharpe_m": sp["sharpe_m"], "cagr": sp["cagr"]},
            "break_even_bps": be, "break_even_censored": cens,
            "quarterly": quarterly(net_m),
            "pending_held_end": int(held_end[m]),
        }

    worse = []
    if "both" in meth and "factor_only" in meth:
        qb, qf = meth["both"]["quarterly"], meth["factor_only"]["quarterly"]
        worse = [{"quarter": k, "both": qb[k], "factor_only": qf[k], "diff": qb[k] - qf[k]}
                 for k in sorted(qb) if k in qf and qb[k] < qf[k]]

    timing = {}
    for k, d in enumerate(m for m in DYNAMIC if m in meth):
        timing[d] = {}
        for j, ref in enumerate(("static", f"static_matched_{d}")):
            if ref not in net_x:
                continue
            a, b = net_x[d].align(net_x[ref], join="inner")
            timing[d][f"vs_{'static' if ref == 'static' else 'static_matched'}"] = sharpe_diff_test(
                a.values, b.values, block=bcfg.block_months, n_boot=bcfg.n, seed=cfg.seed + 200 + 10 * k + j)

    # ---- diagnostics ---------------------------------------------------------------
    subs = []
    if period in ("train", "validation"):
        for lo, hi in getattr(cfg.evaluation.subperiods, period):
            lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
            row = {"start": lo.strftime("%Y-%m-%d"), "end": hi.strftime("%Y-%m-%d")}
            for f in ("mom", "lv"):
                qi = q_df[(q_df.factor == f)]
                ins = qi[qi["date"].isin(subperiod_decisions(ts, t_end, lo, hi))]
                ici = ic_df[(ic_df.factor == f) & ic_df["date"].isin(ins["date"])]
                row[f"{f}_ic_mean"] = float(ici["ic"].mean())
                row[f"{f}_q5_q1_mean"] = float(ins["q5_q1"].mean())
            for d in DYNAMIC:
                if d in net_x and "static" in net_x:
                    a = net_x[d][(net_x[d].index >= lo) & (net_x[d].index <= hi)]
                    b = net_x["static"].reindex(a.index)
                    row[f"{d}_sharpe_diff_vs_static"] = sharpe(a.values) - sharpe(b.values)
            subs.append(row)
    ff = md.panel.realized("close", end=t_end, start=ts[0], allow_holdout=md.allow_holdout)
    french = {"corr": float("nan"), "n": 0}
    if "FF_MOM" in ff.columns:
        ffm = ff["FF_MOM"].dropna()
        nxt = holding_ends(ts, t_end)
        x = pd.Series({t: qm.loc[t, "q5_q1"] for t in ts if nxt[t] in ffm.index})
        y = pd.Series({t: ffm.loc[nxt[t]] for t in ts if nxt[t] in ffm.index})
        ok = x.notna() & y.notna()
        if ok.sum() >= 3:
            french = {"corr": float(np.corrcoef(x[ok], y[ok])[0, 1]), "n": int(ok.sum())}

    spy = spy_perf(md, ts, t_end)
    coverage = _coverage_banner(paths)
    metrics = {
        "run_id": run_id, "period": period, "fixture": bool(paths.fixture),
        "period_start": ts[0].strftime("%Y-%m-%d"), "period_end": t_end.strftime("%Y-%m-%d"),
        "first_month_end": (ts[1] if len(ts) > 1 else t_end).strftime("%Y-%m-%d"),
        "n_months": len(ts), "actor": actor, "experiment": experiment, "parent_run_id": parent_run_id or None,
        "config_hash": None, "snapshot_id": cfg.data.snapshot_id, "coverage_banner": coverage,
        "factors": factors, "state_table": state_table.to_dict("records"), "primary_contrast": primary,
        "methods": meth, "benchmarks": {"ew": {"gross": ew_perf}, "spy": spy},
        "both_worse_than_factor_only_quarters": worse, "timing_value": timing,
        "diagnostics": {"subperiods": subs, "french_mom_corr": french["corr"], "french_n": french["n"],
                        "note": "French momentum correlation is a diagnostic only; never gated."},
        "all_cash_months": len(core["all_cash"]),
        "_base_cost": float(cfg.costs_bps.base),
        "pending_note": "pending = prices stop within end_of_data_pending_days of the data end; kept at last close",
    }
    from src.config import config_hash

    metrics["config_hash"] = config_hash(cfg)
    from src.eval.trace_files import stock_returns_long

    tables = {"ic_series": ic_df, "quintile_returns": q_df, "state_table": state_table,
              "stock_returns": stock_returns_long(sr_rows)}
    return metrics, tables


def port_monthly_ew(core, port) -> pd.DataFrame:
    nav = core["sleeve_navs"]["ew"]
    pts = list(core["ts"]) + [core["t_end"]]
    v = nav.loc[pts].values
    rate = pd.Series(port.inp.cash_rate, index=port.inp.dates).reindex(pts).values
    r = v[1:] / v[:-1] - 1
    return pd.DataFrame({"date": pts[1:], "ret": r, "excess": r - rate[:-1] / 12})


def spy_perf(md, ts, t_end) -> dict:
    pts = list(ts) + [t_end]
    px = md.panel.realized("adj_close", end=t_end, start=ts[0], allow_holdout=md.allow_holdout)
    if "SPY" not in px.columns:
        return {}
    s = px["SPY"].ffill().reindex(pts).values
    rate = md.panel.realized("close", end=t_end, start=ts[0], allow_holdout=md.allow_holdout)
    rf = rate["DTB3"].ffill().reindex(pts).fillna(0).values if "DTB3" in rate.columns else np.zeros(len(pts))
    r = s[1:] / s[:-1] - 1
    return perf(pd.DataFrame({"date": pts[1:], "ret": r, "excess": r - rf[:-1] / 12}))


def _coverage_banner(paths) -> bool:
    p = paths.reports / "coverage_summary.json"
    if not p.exists():
        return False
    return bool(json.loads(p.read_text(encoding="utf-8")).get("banner", False))


def finalize_dsr(metrics: dict, port, trials: tuple) -> None:
    n_trials, var_sr = trials
    metrics["dsr_inputs"] = {"n_trials": int(n_trials), "var_sharpe": var_sr}
    for m, d in metrics["methods"].items():
        x = port.monthly(port.results[(m, float(port_base_cost(metrics)), "base")])["excess"].values
        d["dsr"] = dsr_for_series(x, max(int(n_trials), 1), var_sr)


def port_base_cost(metrics: dict) -> float:
    return float(metrics.get("_base_cost", 7.0))


def write_metrics(path: Path, metrics: dict, repo: Path) -> dict:
    import jsonschema

    m = clean({k: v for k, v in metrics.items() if not k.startswith("_")})
    schema = json.loads((Path(repo) / "schemas" / "metrics.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(m, schema)
    text = json.dumps(m, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
    return m
