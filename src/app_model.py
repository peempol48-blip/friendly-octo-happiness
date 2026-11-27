"""Read-only display model for app.py (CLAUDE.md §13.2). No computation, no network, no key.

Every metrics-derived number shown in the app comes from a `Table`, and every numeric cell of a
Table records the metrics.json path it was read from, so tests can check each displayed number
against metrics.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.checkpoints import load_checks
from src.paths import Paths, get_paths

BANNER_COVERAGE = "ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น"
BANNER_HANDTRACE = "สูตรยังไม่ได้ตรวจด้วยมือ"
INSUFFICIENT = "ข้อมูลไม่พอ"
NOT_INVESTABLE = "attribution benchmark, not investable (uses the full-period average weight)"


@dataclass
class Table:
    key: str
    title: str
    df: pd.DataFrame            # what the app shows
    paths: pd.DataFrame         # same shape: metrics.json path per numeric cell, "" otherwise


def lookup(m: dict, path: str):
    cur = m
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _num(m, path):
    try:
        v = lookup(m, path)
    except (KeyError, IndexError, TypeError):
        return None
    return v


def build_table(m: dict, key: str, title: str, index_name: str, rows: list[tuple[str, list[tuple[str, str]]]],
                text_cols: dict[str, dict] | None = None) -> Table:
    """rows: [(row_label, [(column, metrics_path), ...])]; text_cols: {column: {row_label: text}}."""
    data, paths = [], []
    for label, cells in rows:
        d, p = {index_name: label}, {index_name: ""}
        for col, path in cells:
            d[col] = _num(m, path)
            p[col] = path
        for col, vals in (text_cols or {}).items():
            d[col] = vals.get(label, "")
            p[col] = ""
        data.append(d)
        paths.append(p)
    df = pd.DataFrame(data)
    num_cols = [c for c in df.columns if c != index_name and c not in (text_cols or {})]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return Table(key=key, title=title, df=df, paths=pd.DataFrame(paths))


# ----------------------------------------------------------------------------- tables
def factor_tables(m: dict) -> list[Table]:
    names = {"mom": "Momentum", "lv": "Low Vol"}
    ic = build_table(m, "rank_ic", "Rank IC (Spearman, monthly)", "factor",
                     [(names[f], [("mean IC", f"factors.{f}.ic.mean"), ("NW t", f"factors.{f}.ic.nw_t"),
                                  ("ICIR", f"factors.{f}.ic.icir"), ("months", f"factors.{f}.ic.n")])
                      for f in ("mom", "lv")])
    q = build_table(m, "quintiles", "Mean forward return by quintile (Q5 = top)", "factor",
                    [(names[f], [(f"Q{i}", f"factors.{f}.quintiles.Q{i}") for i in range(1, 6)]
                      + [("Q5-Q1", f"factors.{f}.q5_q1.mean"), ("Q5-Q1 NW t", f"factors.{f}.q5_q1.nw_t"),
                         ("Q5-EW", f"factors.{f}.q5_minus_ew.mean"), ("Q5-EW NW t", f"factors.{f}.q5_minus_ew.nw_t")])
                     for f in ("mom", "lv")])
    rows, flags = [], {}
    for k, r in enumerate(m["state_table"]):
        label = f"{names[r['factor']]} · {r['state']}"
        rows.append((label, [("mean Q5-Q1", f"state_table.{k}.mean"), ("t", f"state_table.{k}.t"),
                             ("months", f"state_table.{k}.months"), ("episodes", f"state_table.{k}.episodes")]))
        flags[label] = INSUFFICIENT if r["insufficient"] else ""
    st = build_table(m, "state_table", "Q5-Q1 by market state at T", "factor · state", rows, {"flag": flags})
    pc = m["primary_contrast"]
    prim = build_table(m, "primary_contrast", "Primary contrast: Momentum Q5-Q1, Up minus Down trend (one-sided)",
                       "statistic", [("Momentum Q5-Q1", [
                           ("Up mean", "primary_contrast.up_mean"), ("Down mean", "primary_contrast.down_mean"),
                           ("difference", "primary_contrast.diff"), ("p (one-sided)", "primary_contrast.p_one_sided"),
                           ("Up months", "primary_contrast.up_months"), ("Down months", "primary_contrast.down_months"),
                           ("Up episodes", "primary_contrast.up_episodes"),
                           ("Down episodes", "primary_contrast.down_episodes")])],
                       {"flag": {"Momentum Q5-Q1": INSUFFICIENT if pc["insufficient"] else ""}})
    return [ic, q, st, prim]


def method_tables(m: dict) -> list[Table]:
    methods = list(m["methods"])
    labels = {k: (NOT_INVESTABLE if not v["investable"] else "investable") for k, v in m["methods"].items()}
    main = build_table(m, "methods", "Methods (net = after 7 bps per side; gross = no costs)", "method",
                       [(k, [("net Sharpe (ann.)", f"methods.{k}.net.sharpe_ann"),
                             ("gross Sharpe (ann.)", f"methods.{k}.gross.sharpe_ann"),
                             ("net CAGR", f"methods.{k}.net.cagr"), ("gross CAGR", f"methods.{k}.gross.cagr"),
                             ("vol", f"methods.{k}.net.vol"), ("max drawdown", f"methods.{k}.net.max_dd"),
                             ("turnover / rebalance", f"methods.{k}.turnover_per_rebalance"),
                             ("cost drag / yr", f"methods.{k}.cost_drag_annual"),
                             ("break-even bps", f"methods.{k}.break_even_bps"),
                             ("avg w_MOM", f"methods.{k}.avg_w_mom"), ("DSR", f"methods.{k}.dsr.dsr"),
                             ("pending held at end", f"methods.{k}.pending_held_end")])
                        for k in methods], {"type": labels})
    cost_keys = list(next(iter(m["methods"].values()))["costs"])
    costs = build_table(m, "costs", "Cost sensitivity: net monthly Sharpe and CAGR; stress haircut", "method",
                        [(k, [(f"Sharpe_m @{c} bps", f"methods.{k}.costs.{c}.net_sharpe_m") for c in cost_keys]
                          + [(f"CAGR @{c} bps", f"methods.{k}.costs.{c}.cagr") for c in cost_keys]
                          + [("Sharpe_m stress haircut", f"methods.{k}.stress_haircut.net_sharpe_m")])
                         for k in methods])
    rows = []
    for d, refs in m["timing_value"].items():
        for ref in refs:
            rows.append((f"{d} vs {ref}", [("Sharpe_m difference", f"timing_value.{d}.{ref}.diff"),
                                           ("p (one-sided)", f"timing_value.{d}.{ref}.p_one_sided"),
                                           ("90% CI low", f"timing_value.{d}.{ref}.ci90.0"),
                                           ("90% CI high", f"timing_value.{d}.{ref}.ci90.1")]))
    timing = build_table(m, "timing", "Timing value: dynamic minus static and static_matched (paired block bootstrap)",
                         "comparison", rows)
    qs = sorted(next(iter(m["methods"].values()))["quarterly"])
    quarterly = build_table(m, "quarterly", "Quarterly net returns", "quarter",
                            [(q, [(k, f"methods.{k}.quarterly.{q}") for k in methods]) for q in qs])
    worse = build_table(m, "both_worse", "Quarters where Both did worse than Factor-only (market information hurt)",
                        "quarter", [(r["quarter"], [("both", f"both_worse_than_factor_only_quarters.{i}.both"),
                                                    ("factor_only", f"both_worse_than_factor_only_quarters.{i}.factor_only"),
                                                    ("difference", f"both_worse_than_factor_only_quarters.{i}.diff")])
                                    for i, r in enumerate(m["both_worse_than_factor_only_quarters"])])
    bench = build_table(m, "benchmarks", "Benchmarks", "benchmark",
                        [("EW universe (gross)", [("Sharpe (ann.)", "benchmarks.ew.gross.sharpe_ann"),
                                                  ("CAGR", "benchmarks.ew.gross.cagr"),
                                                  ("max drawdown", "benchmarks.ew.gross.max_dd")]),
                         ("SPY total return", [("Sharpe (ann.)", "benchmarks.spy.sharpe_ann"),
                                               ("CAGR", "benchmarks.spy.cagr"), ("max drawdown", "benchmarks.spy.max_dd")])])
    diag = build_table(m, "diagnostics", "Diagnostics (never gated)", "diagnostic",
                       [("French momentum correlation", [("value", "diagnostics.french_mom_corr"),
                                                          ("months", "diagnostics.french_n")])])
    return [main, costs, timing, quarterly, worse, bench, diag]


def agent_table(variant: dict, parent: dict) -> Table:
    vp = variant["vs_parent"]
    k = vp["method"]
    merged = {"variant": variant, "parent": parent}
    return build_table(merged, "agent_before_after", f"Before / after on method `{k}` (validation)", "run",
                       [(who, [("net Sharpe (ann.)", f"{who}.methods.{k}.net.sharpe_ann"),
                               ("gross CAGR", f"{who}.methods.{k}.gross.cagr"),
                               ("net CAGR", f"{who}.methods.{k}.net.cagr"),
                               ("cost drag / yr", f"{who}.methods.{k}.cost_drag_annual"),
                               ("turnover / rebalance", f"{who}.methods.{k}.turnover_per_rebalance"),
                               ("DSR", f"{who}.methods.{k}.dsr.dsr")]) for who in ("parent", "variant")])


# ----------------------------------------------------------------------------- context
@dataclass
class AppContext:
    paths: Paths
    fixture: bool
    runs: list
    train: dict | None
    validation: dict | None
    agent_dir: Path | None
    checks: dict
    coverage: dict
    holdout_dir: Path | None


def _load(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_context(fixture: bool) -> AppContext:
    from src.runs import RunLookupError, latest_pair, list_runs

    paths = get_paths(fixture)
    runs = list_runs(paths)
    try:
        tr, va = latest_pair(paths)
        train, validation = {**_load(tr["dir"] / "metrics.json"), "_dir": tr["dir"]}, \
            {**_load(va["dir"] / "metrics.json"), "_dir": va["dir"]}
    except RunLookupError:
        train = validation = None
    agent_dir = None
    if validation:
        ag = [r for r in runs if r["experiment"] != "baseline" and r["parent_run_id"] == validation["run_id"]
              and (r["dir"] / "memo.md").exists()]
        agent_dir = ag[-1]["dir"] if ag else None
    cov_p = paths.reports / "coverage_summary.json"
    hold = paths.holdout_report if (paths.holdout_report / "summary.md").exists() else None
    return AppContext(paths=paths, fixture=fixture, runs=runs, train=train, validation=validation,
                      agent_dir=agent_dir, checks=load_checks(paths.human_checks),
                      coverage=_load(cov_p) if cov_p.exists() else {}, holdout_dir=hold)


def banners(ctx: AppContext) -> list[str]:
    out = []
    if ctx.coverage.get("banner"):
        out.append(BANNER_COVERAGE)
    if not ctx.checks.get("hand_trace_verified"):
        out.append(BANNER_HANDTRACE)
    return out
