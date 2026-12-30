"""Backtest engine (CLAUDE.md §10).

S3 market state -> S4 signals -> S5 sleeves, benchmark, RS63, ActiveDD21 -> S6 weights -> S7 execution.
Every decision at T reads data through PITView(as_of=T). The engine writes its own ledger rows and
run_manifest.json; a run that fails is still ledgered (status invalid).
"""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import config_hash
from src.execution import AccountingError, SimInputs, simulate
from src.ledger import append_rows, trials_in_period
from src.manifest import determinism_hash, git_info, sha256_file, utc_now, write_json, write_run_manifest
from src.pit import Panel
from src.signals import score_month
from src.states import episode_ids, market_state_at
from src.weights import DYNAMIC, METHODS, combine_stock_weights, method_weights

SLEEVE_BUFFER_MONTHS = 15      # sleeve history before the first decision, so RS63/ActiveDD21 exist
DETERMINISM_REBALANCES = 24    # G0: re-run of the first 24 rebalances
INVESTABLE = ("static", *DYNAMIC)
SCORE_COLS = ["date", "id", "priced", "mom", "lv", "mom_n", "lv_n", "mom_eligible", "lv_eligible",
              "mom_pct", "lv_pct", "mom_q", "lv_q", "in_mom_sleeve", "in_lv_sleeve", "hold_mom", "hold_lv"]


class EngineError(Exception):
    pass


@dataclass
class MarketData:
    panel: Panel
    universe: pd.DataFrame
    status: pd.DataFrame
    days: pd.DatetimeIndex
    allow_holdout: bool = False

    @property
    def month_ends(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self.universe["date"].unique()))

    def members(self, t) -> list[str]:
        u = self._by_date()
        return u.get(pd.Timestamp(t), [])

    def _by_date(self):
        if not hasattr(self, "_members_cache"):
            object.__setattr__(self, "_members_cache",
                               {d: sorted(g["id"].tolist()) for d, g in self.universe.groupby("date")})
        return self._members_cache


class NotBuiltError(EngineError):
    """The built data is missing or does not match the config or the confirmed files; nothing was computed."""


def check_built(cfg, paths) -> None:
    p = paths.processed
    if not (p / "panel_dev.parquet").exists():
        raise NotBuiltError(f"no processed panel at {p}; run `build` first")
    bm_path = p / "build_manifest.json"
    bm = json.loads(bm_path.read_text(encoding="utf-8")) if bm_path.exists() else {}
    built = bm.get("snapshot_id")
    if built != cfg.data.snapshot_id:
        raise NotBuiltError(f"the panel at {p} was built from snapshot {built}, the config asks for "
                            f"{cfg.data.snapshot_id}; run `build` first")
    from src.data.build_panel import DEV_FILES
    from src.runs import unbuilt_changes

    now = {n: sha256_file(p / n) if (p / n).exists() else None for n in DEV_FILES}
    changed = [f"data/{n}" for n in unbuilt_changes(paths)]
    changed += [n for n in DEV_FILES if bm.get("files", {}).get(n) != now[n]]
    if changed:
        raise NotBuiltError(f"{', '.join(changed)} changed since the last build; run `build` first")


def load_dev_data(cfg, paths) -> MarketData:
    check_built(cfg, paths)
    p = paths.processed
    panel = Panel.load(p, holdout_start=cfg.holdout_start)
    cal = pd.read_parquet(p / "calendar.parquet")
    return MarketData(panel=panel, universe=pd.read_parquet(p / "universe.parquet"),
                      status=pd.read_parquet(p / "price_status.parquet"), days=pd.DatetimeIndex(cal["date"]))


def decision_dates(md: MarketData, cfg, period: str, data_end=None) -> tuple[list, pd.Timestamp]:
    """Decision dates T whose holding month ends inside the period, and the period's last month-end.

    The first decision is the last month-end before the period (if it is in the universe), so the
    period's first month is evaluated; the last month-end of the period is the valuation end only.
    """
    start, end = cfg.period_bounds(period, data_end)
    me = md.month_ends
    in_p = me[(me >= start) & (me <= end)]
    if len(in_p) < 2:
        raise EngineError(f"period {period} has fewer than 2 month-ends in the universe")
    prev = me[me < start]
    t0 = prev[-1] if len(prev) else in_p[0]
    t_end = in_p[-1]
    ts = list(me[(me >= t0) & (me < t_end)])
    return ts, t_end


# ----------------------------------------------------------------------------- sleeves
def _eq(ids) -> pd.Series:
    ids = list(ids)
    return pd.Series(1.0 / len(ids), index=ids) if ids else pd.Series(dtype=float)


def buffered_sleeve(sc: pd.DataFrame, factor: str, prev: set, buffer: float) -> list[str]:
    """hold_buffer = b: keep current holdings still in the top b of ranks, then fill free slots from
    the top 20% (Q5) by score, up to the Q5 count."""
    elig = sc[sc[f"{factor}_eligible"]]
    n_q5 = int((elig[f"{factor}_q"] == 5).sum())
    if n_q5 == 0:
        return []
    order = [f"{factor}_pct", "id"]
    keep = elig[elig["id"].isin(prev) & (elig[f"{factor}_pct"] >= (1 - buffer) * 100)]
    keep = keep.sort_values(order, ascending=[False, True])["id"].tolist()[:n_q5]
    q5 = elig[elig[f"{factor}_q"] == 5].sort_values(order, ascending=[False, True])["id"].tolist()
    out = list(keep)
    for i in q5:
        if len(out) >= n_q5:
            break
        if i not in out:
            out.append(i)
    return sorted(out)


def sim_inputs(md: MarketData, ids: list, start, end) -> SimInputs:
    days = md.days[(md.days >= start) & (md.days <= end)]
    kw = {"end": end, "start": start, "allow_holdout": md.allow_holdout}
    ao = md.panel.realized("adj_open", **kw).reindex(index=days, columns=ids)
    ac = md.panel.realized("adj_close", **kw).reindex(index=days, columns=ids)
    rate = md.panel.realized("close", **kw).reindex(index=days)
    rate = rate["DTB3"].ffill().fillna(0.0) if "DTB3" in rate.columns else pd.Series(0.0, index=days)
    st = md.status.set_index("id")
    exit_idx = np.full(len(ids), -1)
    exit_px = np.full(len(ids), np.nan)
    acw = md.panel.wide("adj_close")
    for j, i in enumerate(ids):
        if i in st.index and st.at[i, "status"] == "terminated":
            ed = st.at[i, "exit_date"]
            if pd.notna(ed) and ed in days:
                exit_idx[j] = days.get_loc(ed)
                exit_px[j] = acw.at[st.at[i, "last_date"], i]
    return SimInputs(dates=days, ids=list(ids), adj_open=ao.to_numpy(float), adj_close=ac.to_numpy(float),
                     cash_rate=rate.to_numpy(float), exit_idx=exit_idx, exit_price=exit_px)


def _rebalances(days: pd.DatetimeIndex, ids: list, targets_by_date: dict) -> dict:
    pos = {i: j for j, i in enumerate(ids)}
    out = {}
    for t, w in targets_by_date.items():
        arr = np.zeros(len(ids))
        for i, v in w.items():
            arr[pos[i]] = v
        out[days.get_loc(t)] = arr
    return out


def factor_strength(navs: pd.DataFrame, ts: list, cfg) -> pd.DataFrame:
    """Active63_f = 63-day sleeve return - 63-day EW return; RS63 = Active63_MOM - Active63_LV.
    ActiveDD21 = sqrt(mean(min(a_t,0)^2) over 21 days)*sqrt(252), a_t = sleeve - EW daily return;
    its percentile is against the sleeve's own history before T (>= history_min_days values)."""
    w = cfg.factor_strength.active_window
    dw = cfg.active_downside.window
    hmin = cfg.active_downside.history_min_days
    pos = {d: k for k, d in enumerate(navs.index)}
    ret = navs.pct_change()
    out = pd.DataFrame(index=pd.DatetimeIndex(ts, name="date"))
    for f in ("mom", "lv"):
        a63 = navs[f].pct_change(w) - navs["ew"].pct_change(w)
        a63.iloc[: w + 1] = np.nan     # the window must start after the first (all-cash) day
        a = ret[f] - ret["ew"]
        dd = np.sqrt((np.minimum(a, 0.0) ** 2).rolling(dw, min_periods=dw).mean()) * np.sqrt(252)
        dd.iloc[: dw + 1] = np.nan
        out[f"active63_{f}"] = [a63.iloc[pos[t]] for t in ts]
        out[f"activedd21_{f}"] = [dd.iloc[pos[t]] for t in ts]
        pct = []
        for t in ts:
            hist = dd.iloc[: pos[t]].dropna()
            x = dd.iloc[pos[t]]
            pct.append(float(100 * (hist <= x).mean()) if len(hist) >= hmin and np.isfinite(x) else np.nan)
        out[f"activedd21_{f}_pct"] = pct
    out["rs63"] = out["active63_mom"] - out["active63_lv"]
    return out[["active63_mom", "active63_lv", "rs63", "activedd21_mom", "activedd21_lv",
                "activedd21_mom_pct", "activedd21_lv_pct"]]


# ----------------------------------------------------------------------------- core
def run_core(md: MarketData, cfg, ts: list, t_end, variant: dict | None = None) -> dict:
    ms = md.month_ends
    p0 = ms.get_loc(ts[0])
    buffer_dates = list(ms[max(0, p0 - SLEEVE_BUFFER_MONTHS):p0])
    all_dates = buffer_dates + list(ts)
    tset = set(ts)
    buf = float(variant["params"]["buffer"]) if variant and variant.get("type") == "hold_buffer" else None

    rows, skipped, prev = [], {}, {"mom": set(), "lv": set()}
    for t in all_dates:
        view = md.panel.view(t, allow_holdout=md.allow_holdout)
        sc, sk = score_month(view, md.members(t), cfg)
        sc = sc.reset_index()
        sc.insert(0, "date", pd.Timestamp(t))
        for f in ("mom", "lv"):
            sc[f"in_{f}_sleeve"] = sc[f"{f}_eligible"] & (sc[f"{f}_q"] == 5) & (not sk[f])
            if buf is not None and t in tset and not sk[f]:
                held = set(buffered_sleeve(sc, f, prev[f], buf))
                sc[f"hold_{f}"] = sc["id"].isin(held)
            else:
                sc[f"hold_{f}"] = sc[f"in_{f}_sleeve"]
            if t in tset:
                prev[f] = set(sc.loc[sc[f"hold_{f}"], "id"])
        if t in tset:
            skipped[t] = sk
        rows.append(sc[SCORE_COLS])
    scores = pd.concat(rows, ignore_index=True)
    scores["mom_q"] = scores["mom_q"].astype(float)
    scores["lv_q"] = scores["lv_q"].astype(float)
    for c in ("priced", "mom_eligible", "lv_eligible", "in_mom_sleeve", "in_lv_sleeve", "hold_mom", "hold_lv"):
        scores[c] = scores[c].astype(bool)

    # S3 market state at each decision date
    st = pd.DataFrame([market_state_at(md.panel.view(t, allow_holdout=md.allow_holdout), cfg) for t in ts])
    st["episode_id"] = episode_ids(st["state"]).values
    st["trend_episode_id"] = episode_ids(st["trend"]).values
    states = st[["date", "close", "sma200", "vol21", "vol_pct", "trend", "stress", "state", "episode_id",
                 "trend_episode_id"]].reset_index(drop=True)

    # S5 sleeves and EW benchmark (gross, base haircut) over buffer + period
    by_date = {d: g for d, g in scores.groupby("date")}
    sleeve_t = {f: {} for f in ("mom", "lv", "ew")}
    for t in all_dates:
        g = by_date[t]
        sleeve_t["mom"][t] = _eq(g.loc[g["in_mom_sleeve"], "id"])
        sleeve_t["lv"][t] = _eq(g.loc[g["in_lv_sleeve"], "id"])
        sleeve_t["ew"][t] = _eq(g.loc[g["mom_eligible"] | g["lv_eligible"], "id"])
    ids = sorted({i for f in sleeve_t for w in sleeve_t[f].values() for i in w.index})
    inp = sim_inputs(md, ids, all_dates[0], t_end)
    navs = {}
    for f in ("mom", "lv", "ew"):
        res = simulate(inp, _rebalances(inp.dates, ids, sleeve_t[f]), cost_bps=0.0,
                       haircut=cfg.data.delist_haircut.base, tol=cfg.gates.accounting_tol)
        navs[f] = res.nav
    navs = pd.DataFrame(navs)
    navs.index.name = "date"
    fs = factor_strength(navs, ts, cfg)

    # S6 weights
    sk_df = pd.DataFrame(skipped).T.reindex(pd.DatetimeIndex(ts)).astype(bool)
    w = method_weights(states.set_index("date")["state"], fs["rs63"], sk_df, cfg)
    trows = []
    for t in ts:
        g = by_date[t]
        mom_w = _eq(g.loc[g["hold_mom"], "id"])
        lv_w = _eq(g.loc[g["hold_lv"], "id"])
        for m in METHODS:
            wm = w.at[t, m]
            if not np.isfinite(wm):
                continue  # both factors skipped: all cash
            cw = combine_stock_weights(float(wm), mom_w, lv_w)
            trows += [(t, m, i, float(v)) for i, v in cw.items()]
    targets = pd.DataFrame(trows, columns=["date", "method", "id", "weight"])
    targets = targets.sort_values(["date", "method", "id"]).reset_index(drop=True)
    all_cash = [t for t in ts if not np.isfinite(w.loc[t, "static"])]
    return {"scores": scores, "states": states, "skipped": sk_df, "factor_strength": fs, "w_mom": w,
            "targets": targets, "sleeve_navs": navs, "all_cash": all_cash, "ts": list(ts), "t_end": t_end}


# ----------------------------------------------------------------------------- portfolios
@dataclass
class Portfolios:
    inp: SimInputs
    ids: list
    ts: list
    t_end: pd.Timestamp
    reb: dict
    results: dict = field(default_factory=dict)

    def run(self, method: str, cost: float, haircut_name: str, haircut: float, tol: float):
        key = (method, float(cost), haircut_name)
        if key not in self.results:
            self.results[key] = simulate(self.inp, self.reb[method], cost_bps=float(cost), haircut=haircut, tol=tol)
        return self.results[key]

    def monthly(self, res) -> pd.DataFrame:
        pts = list(self.ts) + [self.t_end]
        nav = res.nav.loc[pts]
        rate = pd.Series(self.inp.cash_rate, index=self.inp.dates).loc[pts]
        r = nav.values[1:] / nav.values[:-1] - 1.0
        rf = rate.values[:-1] / 12.0
        return pd.DataFrame({"date": pts[1:], "ret": r, "excess": r - rf})


def build_portfolios(md: MarketData, core: dict, methods: list) -> Portfolios:
    t = core["targets"]
    t = t[t["method"].isin(methods)]
    ids = sorted(t["id"].unique())
    inp = sim_inputs(md, ids, core["ts"][0], core["t_end"])
    reb = {}
    for m in methods:
        sub = t[t["method"] == m]
        tb = {d: pd.Series(g["weight"].values, index=g["id"].values) for d, g in sub.groupby("date")}
        for d in core["ts"]:
            tb.setdefault(d, pd.Series(dtype=float))
        reb[m] = _rebalances(inp.dates, ids, tb)
    return Portfolios(inp=inp, ids=ids, ts=core["ts"], t_end=core["t_end"], reb=reb)


# ----------------------------------------------------------------------------- G0
def g0_checks(cfg, paths, md, core, port, period, accounting_ok: bool) -> dict:
    checks, notes = {}, []
    checks["accounting"] = bool(accounting_ok)
    t = core["targets"]
    sums = t.groupby(["date", "method"])["weight"].sum()
    bad = sums[(sums - 1.0).abs() > cfg.gates.weight_sum_tol]
    expected = {(d, m) for d in core["ts"] if d not in core["all_cash"] for m in METHODS}
    missing = expected - set(sums.index)
    checks["targets"] = bool(len(bad) == 0 and not t["weight"].isna().any() and not missing
                             and (t["weight"] >= 0).all())
    if not checks["targets"]:
        notes.append(f"targets: {len(bad)} bad sums, {len(missing)} missing (date, method)")
    # determinism: re-run the first 24 rebalances and compare
    ts = core["ts"]
    k = min(DETERMINISM_REBALANCES, len(ts) - 1)
    sub_ts, sub_end = ts[:k], ts[k]
    core2 = run_core(md, cfg, sub_ts, sub_end, core.get("variant"))
    sel = lambda tt: tt[tt["date"].isin(sub_ts) & tt["method"].isin(INVESTABLE)].reset_index(drop=True)  # noqa: E731
    h1 = determinism_hash(sel(core["targets"]), ["date", "method", "id"])
    h2 = determinism_hash(sel(core2["targets"]), ["date", "method", "id"])
    p2 = build_portfolios(md, core2, ["static"])
    hc = cfg.data.delist_haircut.base
    m1 = port.monthly(port.run("static", cfg.costs_bps.base, "base", hc, cfg.gates.accounting_tol))
    m2 = p2.monthly(p2.run("static", cfg.costs_bps.base, "base", hc, cfg.gates.accounting_tol))
    m1 = m1[m1["date"] <= sub_end].reset_index(drop=True)
    checks["determinism"] = bool(h1 == h2 and determinism_hash(m1, ["date"]) == determinism_hash(m2, ["date"]))
    if not checks["determinism"]:
        notes.append("determinism: re-run of the first rebalances differs")
    # holdout untouched
    if period == "holdout":
        checks["holdout_untouched"] = True
    else:
        ok = core["scores"]["date"].max() < cfg.holdout_start and core["t_end"] < cfg.holdout_start
        bm_path = paths.processed / "build_manifest.json"
        if bm_path.exists() and paths.holdout_panel.exists():
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
            ok = ok and sha256_file(paths.holdout_panel) == bm["holdout"]["sha256"]
        checks["holdout_untouched"] = bool(ok)
        if not ok:
            notes.append("holdout: file hash changed or outputs reach holdout dates")
    return {"pass": all(checks.values()), "checks": checks, "notes": notes}


# ----------------------------------------------------------------------------- run
@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    metrics: dict


def new_run_id(runs_dir: Path, period: str) -> str:
    base = f"{utc_now().replace('-', '').replace(':', '').replace('Z', '')}_{period}"
    rid, k = base, 1
    while (runs_dir / rid).exists():
        k += 1
        rid = f"{base}_{k}"
    return rid


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False)


def run_backtest(cfg, paths, period: str, *, methods="all", actor: str = "human", experiment: dict | None = None,
                 parent_run_id: str = "", notes: str = "", md: MarketData | None = None, data_end=None,
                 status_ok: str = "valid", llm_cost_usd: float = 0.0, log=print) -> RunResult:
    from src.eval.metrics import evaluate, finalize_dsr
    from src.runs import data_fingerprint

    method_list = list(METHODS) if methods in ("all", None) else [m.strip() for m in methods.split(",")]
    unknown = set(method_list) - set(METHODS)
    if unknown:
        raise EngineError(f"unknown methods {sorted(unknown)}")
    if md is None:
        check_built(cfg, paths)          # a refusal before any data is read is not a trial (R31, R33)
    started = utc_now()
    paths.runs.mkdir(parents=True, exist_ok=True)
    run_id = new_run_id(paths.runs, period)
    run_dir = paths.runs / run_id
    run_dir.mkdir(parents=True)
    experiment = experiment or {"type": "baseline", "params": {}}
    commit, _dirty = git_info(paths.repo)
    chash = config_hash(cfg)
    snapshot_id = cfg.data.snapshot_id
    base_row = {"run_id": run_id, "created_utc": started, "git_commit": commit, "config_hash": chash,
                "snapshot_id": snapshot_id, "period": period, "actor": actor,
                "experiment_type": experiment["type"], "params_json": json.dumps(experiment["params"], sort_keys=True),
                "parent_run_id": parent_run_id, "cost_bps": cfg.costs_bps.base, "haircut": "base",
                "llm_cost_usd": llm_cost_usd}
    try:
        md = md or load_dev_data(cfg, paths)
        ts, t_end = decision_dates(md, cfg, period, data_end)
        log(f"[{run_id}] {period}: {len(ts)} rebalances, {ts[0].date()} .. {t_end.date()}")
        core = run_core(md, cfg, ts, t_end, None if experiment["type"] == "baseline" else experiment)
        core["variant"] = None if experiment["type"] == "baseline" else experiment
        port = build_portfolios(md, core, method_list)
        haircuts = {"base": cfg.data.delist_haircut.base, "stress": cfg.data.delist_haircut.stress}
        for m in method_list:
            for c in [0.0, *cfg.costs_all()]:
                for hn, hv in haircuts.items():
                    port.run(m, c, hn, hv, cfg.gates.accounting_tol)
        g0 = g0_checks(cfg, paths, md, core, port, period, accounting_ok=True)
        log(f"[{run_id}] G0 {'pass' if g0['pass'] else 'FAIL'}: {g0['checks']}")
        metrics, tables = evaluate(cfg, paths, md, core, port, period, method_list, run_id=run_id,
                                   experiment=experiment, parent_run_id=parent_run_id, actor=actor)
        metrics["g0"] = g0
        _write_outputs(run_dir, core, port, tables, cfg, method_list)
        status = status_ok if g0["pass"] else "invalid"
        rows = [{**base_row, "method": m, "net_sharpe_m": metrics["methods"][m]["net"]["sharpe_m"],
                 "gross_sharpe_m": metrics["methods"][m]["gross"]["sharpe_m"], "n_months": metrics["n_months"],
                 "g0_pass": g0["pass"], "status": status, "notes": notes} for m in method_list]
        append_rows(paths.ledger, rows)
        finalize_dsr(metrics, port, trials_in_period(paths.ledger, period))
        from src.eval.metrics import write_metrics

        write_metrics(run_dir / "metrics.json", metrics, paths.repo)
    except Exception as e:
        fail = [{**base_row, "method": m, "g0_pass": False, "status": "invalid",
                 "notes": f"{type(e).__name__}: {e}"[:500]} for m in method_list]
        append_rows(paths.ledger, fail)
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    outs = {p.name: p for p in sorted(run_dir.iterdir()) if p.suffix in (".parquet", ".json", ".csv")}
    det = {}
    for name, keys in (("targets", ["date", "method", "id"]), ("scores", ["date", "id"]),
                       ("market_state", ["date"]), ("portfolio_nav", ["date", "method", "cost_bps", "haircut"]),
                       ("monthly_returns", ["date", "method", "cost_bps", "haircut"])):
        det[name] = determinism_hash(pd.read_parquet(run_dir / f"{name}.parquet"), keys)
    write_run_manifest(run_dir / "run_manifest.json",
                       command=f"backtest --period {period}" + (" --fixture" if paths.fixture else ""),
                       cfg_dump=cfg.model_dump(mode="json"), cfg_hash=chash, snapshot_id=snapshot_id,
                       seed=cfg.seed, started_utc=started, outputs=outs, determinism=det, repo_root=paths.repo,
                       extra={"run_id": run_id, "experiment": experiment, "parent_run_id": parent_run_id,
                              "data_hash": data_fingerprint(paths)})
    return RunResult(run_id=run_id, run_dir=run_dir, metrics=metrics)


def _write_outputs(run_dir: Path, core: dict, port: Portfolios, tables: dict, cfg, methods: list) -> None:
    _write_parquet(core["states"], run_dir / "market_state.parquet")
    _write_parquet(core["scores"], run_dir / "scores.parquet")
    sn = core["sleeve_navs"].reset_index()
    _write_parquet(sn[["date", "mom", "lv"]], run_dir / "sleeve_nav.parquet")
    _write_parquet(sn[["date", "ew"]], run_dir / "bench_nav.parquet")
    _write_parquet(core["factor_strength"].reset_index(), run_dir / "factor_strength.parquet")
    _write_parquet(core["targets"], run_dir / "targets.parquet")
    navs, monthly, fills = [], [], []
    for (m, c, h), res in sorted(port.results.items()):
        navs.append(pd.DataFrame({"date": res.nav.index, "method": m, "cost_bps": c, "haircut": h,
                                  "nav": res.nav.values, "cash": res.cash.values}))
        mo = port.monthly(res)
        mo.insert(1, "method", m)
        mo.insert(2, "cost_bps", c)
        mo.insert(3, "haircut", h)
        monthly.append(mo)
        if c == float(cfg.costs_bps.base) and h == "base":
            f = res.fills.copy()
            f.insert(0, "method", m)
            fills.append(f)
    _write_parquet(pd.concat(navs, ignore_index=True), run_dir / "portfolio_nav.parquet")
    _write_parquet(pd.concat(monthly, ignore_index=True), run_dir / "monthly_returns.parquet")
    _write_parquet(pd.concat(fills, ignore_index=True), run_dir / "fills.parquet")
    _write_parquet(tables["ic_series"], run_dir / "ic_series.parquet")
    _write_parquet(tables["quintile_returns"], run_dir / "quintile_returns.parquet")
    from src.eval.by_year import write_by_year
    from src.eval.trace_files import w_mom_long

    write_by_year(run_dir)
    _write_parquet(w_mom_long(core["w_mom"]), run_dir / "w_mom.parquet")
    _write_parquet(tables["stock_returns"], run_dir / "stock_returns.parquet")
    with (run_dir / "state_table.csv").open("w", encoding="utf-8", newline="") as fh:
        tables["state_table"].to_csv(fh, index=False, lineterminator="\n")


__all__ = ["AccountingError", "EngineError", "MarketData", "RunResult", "decision_dates", "load_dev_data",
           "run_backtest", "run_core", "simulate", "write_json"]
