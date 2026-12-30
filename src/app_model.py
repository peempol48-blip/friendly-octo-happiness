"""Read-only display model for app.py (CLAUDE.md §13.2). No computation, no network, no key.

Every metrics-derived number shown in the app comes from a `Table`, and every numeric cell of a
Table records the metrics.json path it was read from, so tests can check each displayed number
against metrics.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.app_text import (  # noqa: F401 - re-exported for app.py and tests
    GLOSSARY,
    HEADLINE_ROWS,
    HOW_IT_WORKS,
    MEMBER_COLUMNS,
    METHOD_DESC,
    MINING_TAB,
    PLAIN_METHOD,
    STATE_DESC,
    WHERE_TO_LOOK,
    column_spec,
    fmt_value,
    source_rows,
    verdicts,
)
from src.checkpoints import load_checks
from src.paths import Paths, get_paths

BANNER_COVERAGE = "ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น"
BANNER_HANDTRACE = "สูตรยังไม่ได้ตรวจด้วยมือ"
BANNER_SURVIVOR = "ข้อมูลมีแต่หุ้นที่รอด: ทดสอบกฎเลือกหุ้นไม่ได้บนข้อมูลนี้"
INSUFFICIENT = "ข้อมูลไม่พอ"
NOT_INVESTABLE = "ตัวเทียบแยกที่มาของผล ลงทุนจริงไม่ได้ (ใช้น้ำหนักเฉลี่ยทั้งช่วงซึ่งต้องรู้อนาคต)"
BANNER_STALE = "ผลที่แสดงมาจากข้อมูลชุดเก่า"
BANNER_EXPLAIN = {
    BANNER_STALE: "ข้อมูลหุ้นถูกแก้หลังจากรันผลชุดนี้ ให้รัน start_lab.bat แล้วเลือกข้อ 3 เพื่อทำผลชุดใหม่",
    BANNER_COVERAGE: "ข้อมูลฟรีไม่มีราคาหุ้นหลายตัวที่ถูกถอดออกจากดัชนีไปแล้ว ผลจึงบอกได้เฉพาะหุ้นที่มีราคาให้คำนวณ",
    BANNER_HANDTRACE: "ตัวเลขผ่านการทดสอบอัตโนมัติแล้ว แต่ยังไม่มีคนคำนวณหุ้นตัวอย่างด้วยมือเทียบกับโปรแกรม",
    BANNER_SURVIVOR: "หุ้นส่วนใหญ่ที่ออกจากดัชนีไม่มีราคาในข้อมูลฟรี ตัวที่ขาดมักเป็นหุ้นที่แย่หรือถูกซื้อกิจการ ผลเทียบกลุ่มบนกับกลุ่มล่าง (Q5−Q1) จึงเอียงสวนทางกับทั้งสองกฎ และยังสรุปไม่ได้ว่ากฎใช้ได้หรือไม่",
}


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
    ic = build_table(m, "rank_ic", "สัญญาณจัดอันดับหุ้นถูกแค่ไหน (Rank IC รายเดือน)", "factor",
                     [(names[f], [("mean IC", f"factors.{f}.ic.mean"), ("NW t", f"factors.{f}.ic.nw_t"),
                                  ("ICIR", f"factors.{f}.ic.icir"), ("months", f"factors.{f}.ic.n")])
                      for f in ("mom", "lv")])
    q = build_table(m, "quintiles", "ผลตอบแทนเดือนถัดไปของหุ้นแต่ละกลุ่ม (Q5 = คะแนนสูงสุด)", "factor",
                    [(names[f], [(f"Q{i}", f"factors.{f}.quintiles.Q{i}") for i in range(1, 6)]
                      + [("Q5-Q1", f"factors.{f}.q5_q1.mean"), ("Q5-Q1 NW t", f"factors.{f}.q5_q1.nw_t"),
                         ("Q5-EW", f"factors.{f}.q5_minus_ew.mean"), ("Q5-EW NW t", f"factors.{f}.q5_minus_ew.nw_t")])
                     for f in ("mom", "lv")])
    rows, flags = [], {}
    for k, r in enumerate(m["state_table"]):
        label = f"{names[r['factor']]} · {STATE_DESC.get(r['state'], r['state'])}"
        rows.append((label, [("mean Q5-Q1", f"state_table.{k}.mean"), ("t", f"state_table.{k}.t"),
                             ("months", f"state_table.{k}.months"), ("episodes", f"state_table.{k}.episodes")]))
        flags[label] = INSUFFICIENT if r["insufficient"] else ""
    st = build_table(m, "state_table", "Q5 − Q1 แยกตามสภาพตลาด ณ วันตัดสินใจ", "factor · state", rows, {"flag": flags})
    pc = m["primary_contrast"]
    prim = build_table(m, "primary_contrast", "คำถามหลัก: Momentum ตอนตลาดขาขึ้นต่างจากขาลงไหม",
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
    labels = {k: (NOT_INVESTABLE if not v["investable"] else "ลงทุนได้จริง") for k, v in m["methods"].items()}
    desc = {k: METHOD_DESC.get(k, "") for k in methods}
    main = build_table(m, "methods", "ผลของแต่ละวิธีผสม (สุทธิ = หลังหักต้นทุน; ก่อนต้นทุน = ไม่หัก)", "method",
                       [(k, [("net Sharpe (ann.)", f"methods.{k}.net.sharpe_ann"),
                             ("gross Sharpe (ann.)", f"methods.{k}.gross.sharpe_ann"),
                             ("net CAGR", f"methods.{k}.net.cagr"), ("gross CAGR", f"methods.{k}.gross.cagr"),
                             ("vol", f"methods.{k}.net.vol"), ("max drawdown", f"methods.{k}.net.max_dd"),
                             ("turnover / rebalance", f"methods.{k}.turnover_per_rebalance"),
                             ("cost drag / yr", f"methods.{k}.cost_drag_annual"),
                             ("break-even bps", f"methods.{k}.break_even_bps"),
                             ("avg w_MOM", f"methods.{k}.avg_w_mom"), ("DSR", f"methods.{k}.dsr.dsr"),
                             ("pending held at end", f"methods.{k}.pending_held_end")])
                        for k in methods], {"description": desc, "type": labels})
    cost_keys = list(next(iter(m["methods"].values()))["costs"])
    costs = build_table(m, "costs", "ถ้าต้นทุนแพงขึ้นยังรอดไหม (และกรณีหุ้นถูกถอดขายได้ต่ำ)", "method",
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
    timing = build_table(m, "timing", "การปรับน้ำหนักตามสภาพตลาดชนะวิธีคงที่ไหม",
                         "comparison", rows)
    qs = sorted(next(iter(m["methods"].values()))["quarterly"])
    quarterly = build_table(m, "quarterly", "ผลตอบแทนสุทธิรายไตรมาส", "quarter",
                            [(q, [(k, f"methods.{k}.quarterly.{q}") for k in methods]) for q in qs])
    worse = build_table(m, "both_worse", "ไตรมาสที่ both แพ้ factor_only (ข้อมูลสภาพตลาดทำให้แย่ลง)",
                        "quarter", [(r["quarter"], [("both", f"both_worse_than_factor_only_quarters.{i}.both"),
                                                    ("factor_only", f"both_worse_than_factor_only_quarters.{i}.factor_only"),
                                                    ("difference", f"both_worse_than_factor_only_quarters.{i}.diff")])
                                    for i, r in enumerate(m["both_worse_than_factor_only_quarters"])])
    bench = build_table(m, "benchmarks", "ตัวเทียบ", "benchmark",
                        [("EW universe (gross)", [("Sharpe (ann.)", "benchmarks.ew.gross.sharpe_ann"),
                                                  ("CAGR", "benchmarks.ew.gross.cagr"),
                                                  ("max drawdown", "benchmarks.ew.gross.max_dd")]),
                         ("SPY total return", [("Sharpe (ann.)", "benchmarks.spy.sharpe_ann"),
                                               ("CAGR", "benchmarks.spy.cagr"), ("max drawdown", "benchmarks.spy.max_dd")])])
    diag = build_table(m, "diagnostics", "ตัวชี้วัดเสริม (ไม่ใช้ตัดสิน Gate)", "diagnostic",
                       [("French momentum correlation", [("value", "diagnostics.french_mom_corr"),
                                                          ("months", "diagnostics.french_n")])])
    return [main, costs, timing, quarterly, worse, bench, diag]


def agent_table(variant: dict, parent: dict) -> Table:
    vp = variant["vs_parent"]
    k = vp["method"]
    merged = {"variant": variant, "parent": parent}
    return build_table(merged, "agent_before_after", f"ก่อนและหลังเปลี่ยนกฎ (วิธี {k}, ช่วง validation)", "run",
                       [(who, [("net Sharpe (ann.)", f"{who}.methods.{k}.net.sharpe_ann"),
                               ("gross CAGR", f"{who}.methods.{k}.gross.cagr"),
                               ("net CAGR", f"{who}.methods.{k}.net.cagr"),
                               ("cost drag / yr", f"{who}.methods.{k}.cost_drag_annual"),
                               ("turnover / rebalance", f"{who}.methods.{k}.turnover_per_rebalance"),
                               ("DSR", f"{who}.methods.{k}.dsr.dsr")]) for who in ("parent", "variant")])


def headline_table(m: dict) -> Table:
    """Growth per year, worst fall and Sharpe for the 50/50 mix, the market-state method and the two benchmarks.
    Rows whose metrics.json prefix is missing are skipped."""
    cols = (("CAGR", "cagr"), ("max drawdown", "max_dd"), ("Sharpe (ann.)", "sharpe_ann"))
    rows, basis = [], {}
    for label, prefix, b in HEADLINE_ROWS:
        if _num(m, prefix) is None:
            continue
        rows.append((label, [(c, f"{prefix}.{k}") for c, k in cols]))
        basis[label] = b
    return build_table(m, "headline", "ถ้าลงทุนตามแต่ละวิธี เงินโตปีละเท่าไร", "portfolio", rows, {"basis": basis})


BOUGHT_COLUMNS = ["id", "mom", "mom_pct", "in_mom_sleeve", "lv", "lv_pct", "in_lv_sleeve"]


def bought_members(members: pd.DataFrame) -> pd.DataFrame:
    """Members held by either sleeve at T. A missing flag (no score, NaN after the merge) means not bought."""
    out = members[BOUGHT_COLUMNS].copy()
    for c in ("in_mom_sleeve", "in_lv_sleeve"):
        out[c] = out[c].eq(True)
    return out[out["in_mom_sleeve"] | out["in_lv_sleeve"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- E5 mining
CAND_NUM = ["ic_mean", "ic_t", "q5q1_mean", "q5q1_t", "active_sharpe_m", "dsr", "dsr_n", "coverage", "corr_mom",
            "corr_lv", "turnover"]
CONFIRM_NUM = ["ic_mean", "ic_t", "q5q1_mean", "q5q1_t", "active_sharpe_m"]
HALF_NUM = ["ic_half1", "ic_half2", "q5q1_half1", "q5q1_half2"]
SESSION_NUM = ["rounds_done", "n_candidates", "n_passed", "spent_usd"]


@dataclass
class MiningView:
    candidates: Table | None      # every formula tried on this snapshot (train)
    confirmations: Table | None   # validation confirm results, once per frozen shortlist
    sessions: Table | None
    series: pd.DataFrame          # session_id, hash, date, ic, q5_q1 (train) for the charts
    report_dirs: dict             # hash -> runs/mining_reports/<hash> with Alphalens files
    mock_sessions: list           # session.json dicts of MOCK MINER sessions
    choices: list                 # (hash, expr) of evaluated formulas, for the chart selector
    n_candidates: int
    n_passed: int
    spent_usd: float


def _cell_table(key: str, title: str, records: list[dict], cols: list[str], num: list[str]) -> Table:
    """records carry each value plus '_src' (where it was read); numeric cells keep that source per cell."""
    df = pd.DataFrame([{c: r.get(c) for c in cols} for r in records], columns=cols)
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    src = pd.DataFrame([{c: (f"{r['_src']}#{c}" if c in num else "") for c in cols} for r in records], columns=cols)
    return Table(key=key, title=title, df=df, paths=src)


def mining_view(paths: Paths, snapshot_id) -> MiningView:
    from src.mining.confirm import load_confirmations
    from src.mining.store import load_candidates, load_series, mining_dir, on_current_data

    cands = load_candidates(paths, snapshot_id)
    recs = []
    for r in cands.to_dict("records"):
        why = r.get("g5_reasons") if r.get("status") == "evaluated" else r.get("reason")
        recs.append({**r, "g5_pass": bool(r.get("g5_pass")), "why": why if isinstance(why, str) else "",
                     "_src": f"mining/{r['session_id']}/candidates.csv@{int(r['idx'])}"})
    cand_tb = _cell_table("mining_candidates", "สูตรทั้งหมดที่ลองแล้ว (ช่วง train)", recs,
                          ["expr", "source", "status", "g5_pass", *CAND_NUM, "causality", "why"], CAND_NUM) \
        if recs else None
    crecs = []
    for res in load_confirmations(paths):
        if str(res.get("snapshot_id")) != str(snapshot_id) or not on_current_data(paths, res):
            continue
        for k, it in enumerate(res["items"]):
            ih = it.get("ic_halves") or [None, None]
            qh = it.get("q5q1_halves") or [None, None]
            crecs.append({**it, "shortlist": res["hash"], "ic_half1": ih[0], "ic_half2": ih[1],
                          "q5q1_half1": qh[0], "q5q1_half2": qh[1], "why": "; ".join(it.get("reasons") or []),
                          "_src": f"mining_confirm/{res['hash']}/result.json@items.{k}"})
    conf_tb = _cell_table("mining_confirm", "ยืนยันบนช่วง validation (ครั้งเดียวต่อ shortlist)", crecs,
                          ["shortlist", "expr", "confirmed", *CONFIRM_NUM, *HALF_NUM, "why"], CONFIRM_NUM + HALF_NUM) \
        if crecs else None
    srecs = []
    for f in sorted(mining_dir(paths).glob("*/session.json")):
        s = _load(f)
        if str(s.get("snapshot_id")) != str(snapshot_id) or not on_current_data(paths, s):
            continue
        srecs.append({**s, "source": s.get("source") or "human (mine eval)", "mock": bool(s.get("mock")),
                      "_src": f"mining/{s['session_id']}/session.json"})
    sess_tb = _cell_table("mining_sessions", "รอบการค้นหา (session)", srecs,
                          ["session_id", "source", "mock", *SESSION_NUM, "stopped"], SESSION_NUM) if srecs else None
    ok = cands[(cands["status"] == "evaluated") & (cands["g5_pass"] == True)] if len(cands) else cands  # noqa: E712
    hashes = [str(h) for h in cands["hash"].dropna().unique()] if len(cands) else []
    ev = cands[cands["status"] == "evaluated"].drop_duplicates("hash") if len(cands) else cands
    series = pd.DataFrame()
    if len(ev):
        series = load_series(paths, ev["hash"].tolist()).merge(ev[["session_id", "hash"]], on=["session_id", "hash"])
    reports = {h: paths.runs / "mining_reports" / h for h in hashes
               if (paths.runs / "mining_reports" / h / "ic.png").exists()}
    return MiningView(
        candidates=cand_tb, confirmations=conf_tb, sessions=sess_tb,
        series=series, report_dirs=reports, mock_sessions=[s for s in srecs if s["mock"]],
        choices=list(zip(ev["hash"].astype(str), ev["expr"].astype(str), strict=True)) if len(ev) else [],
        n_candidates=int(len(cands)),
        n_passed=int(ok["hash"].nunique()) if len(ok) else 0,
        spent_usd=float(sum(float(s.get("spent_usd") or 0.0) for s in srecs)))


# ----------------------------------------------------------------------------- E7 research
@dataclass
class ResearchView:
    session: dict | None
    steps: Table | None
    timeline: Table | None
    lessons: str
    report_md: str
    mock: bool


TIMELINE_COLS = ["round", "role", "family", "formula", "verdict", "reason"]
POSTHOC_ROWS = [
    ("PSR ของ market_only ลบ static", "psr_active_vs_static.market_only"),
    ("PSR ของ factor_only ลบ static", "psr_active_vs_static.factor_only"),
    ("PSR ของ both ลบ static", "psr_active_vs_static.both"),
    ("Sharpe รายเดือนที่เกณฑ์ DSR ต้องการ", "required_sharpe_m_for_dsr"),
    ("Sharpe รายเดือนของ static", "static_sharpe_m"),
    ("Sharpe รายเดือนของการถือทุกตัวเท่ากัน", "ew_sharpe_m"),
    ("จำนวน trial ใน ledger (นับทุกแถว)", "n_trials_raw"),
    ("จำนวน trial ที่ไม่ซ้ำ", "n_trials_distinct"),
    ("IC เฉลี่ยขั้นต่ำที่ตรวจจับได้: Momentum", "min_detectable_ic.mom"),
    ("IC เฉลี่ยขั้นต่ำที่ตรวจจับได้: Low Vol", "min_detectable_ic.lv"),
]


def research_view(paths: Paths) -> ResearchView:
    """The newest research session: its step statuses, the round-by-round trace, lessons and report."""
    from src.research.loop import STEPS, latest_session, load_state

    d = latest_session(paths)
    if d is None:
        return ResearchView(None, None, None, "", "", False)
    state = load_state(d)
    lines = [x for x in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()] \
        if (d / "trace.jsonl").exists() else []
    recs = [{**json.loads(x), "_src": f"research/{d.name}/trace.jsonl@{k}"} for k, x in enumerate(lines)]
    timeline = _cell_table("research_timeline", "เส้นเวลาของวงจรวิจัย (ทีละเหตุการณ์)", recs, TIMELINE_COLS, ["round"])
    srecs = []
    for name in STEPS:
        st = state["steps"].get(name)
        if st is None:
            srecs.append({"step": name, "status": "ยังไม่ถึง", "reason": ""})
            continue
        det = st.get("detail") or {}
        srecs.append({"step": name, "status": st["status"], "reason": str(det.get("reason") or det.get("error") or "")})
    steps = Table(key="research_steps", title="ขั้นของวงจรวิจัย", df=pd.DataFrame(srecs, columns=["step", "status", "reason"]),
                  paths=pd.DataFrame([{"step": "", "status": "", "reason": ""} for _ in srecs]))
    lessons = (d / "lessons.md").read_text(encoding="utf-8") if (d / "lessons.md").exists() else ""
    report = (d / "report.md").read_text(encoding="utf-8") if (d / "report.md").exists() else ""
    return ResearchView(session=state, steps=steps, timeline=timeline, lessons=lessons, report_md=report,
                        mock=bool(state.get("mock")))


def posthoc_table(validation_dir) -> Table | None:
    """Diagnostics added after the baseline results were seen (never gated), train and validation side by side."""
    p = Path(validation_dir) / "diagnostics_posthoc.json"
    if not p.exists():
        return None
    return build_table(_load(p), "posthoc", "ตัวเลขประกอบ (คิดเพิ่มหลังเห็นผล ไม่ใช่เกณฑ์)", "รายการ",
                       [(label, [("train", f"periods.train.{key}"), ("validation", f"periods.validation.{key}")])
                        for label, key in POSTHOC_ROWS])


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
    survivorship: dict = field(default_factory=dict)
    data_stale: bool = False


def _load(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_context(fixture: bool) -> AppContext:
    from src.runs import RunLookupError, is_stale, latest_pair, list_runs

    paths = get_paths(fixture)
    runs = list_runs(paths)
    try:
        tr, va = latest_pair(paths)
        train, validation = {**_load(tr["dir"] / "metrics.json"), "_dir": tr["dir"]}, \
            {**_load(va["dir"] / "metrics.json"), "_dir": va["dir"]}
        stale = is_stale(paths, va)
    except RunLookupError:
        train = validation = None
        stale = False
    agent_dir = None
    if validation:
        ag = [r for r in runs if r["experiment"] != "baseline" and r["parent_run_id"] == validation["run_id"]
              and (r["dir"] / "memo.md").exists()]
        agent_dir = ag[-1]["dir"] if ag else None
    cov_p = paths.reports / "coverage_summary.json"
    surv_p = paths.reports / "survivorship.json"
    hold = paths.holdout_report if (paths.holdout_report / "summary.md").exists() else None
    return AppContext(paths=paths, fixture=fixture, runs=runs, train=train, validation=validation,
                      agent_dir=agent_dir, checks=load_checks(paths.human_checks),
                      coverage=_load(cov_p) if cov_p.exists() else {}, holdout_dir=hold,
                      survivorship=_load(surv_p) if surv_p.exists() else {}, data_stale=stale)


def banners(ctx: AppContext) -> list[str]:
    out = []
    if ctx.data_stale:
        out.append(BANNER_STALE)
    if ctx.coverage.get("banner"):
        out.append(BANNER_COVERAGE)
    if not ctx.checks.get("hand_trace_verified"):
        out.append(BANNER_HANDTRACE)
    if ctx.survivorship.get("survivor_only"):
        out.append(BANNER_SURVIVOR)
    return out



# ----------------------------------------------------------------------------- per year
BY_YEAR_NUM = ["yr_months", "yr_down", "yr_stress", "yr_ew", "yr_mom_ic", "yr_lv_ic", "yr_mom_q5q1", "yr_lv_q5q1"]


def by_year_table(train_dir, validation_dir) -> Table | None:
    """Train and validation per calendar year, read from each run's by_year.csv (cells keep their source)."""
    recs = []
    for period, d in (("train", train_dir), ("validation", validation_dir)):
        p = Path(d) / "by_year.csv" if d else None
        if p is None or not p.exists():
            continue
        for r in pd.read_csv(p).to_dict("records"):
            recs.append({**r, "period": period, "year": int(r["year"]),
                         "_src": f"{period}/by_year.csv@{int(r['year'])}"})
    if not recs:
        return None
    return _cell_table("by_year", "ผลแต่ละปี: train และ validation", recs, ["period", "year", *BY_YEAR_NUM],
                       BY_YEAR_NUM)


def by_year_summary(tb: Table) -> list[str]:
    """Plain counts read off the table: in how many years each rule ranked stocks the right way."""
    out = []
    for period in ("train", "validation"):
        d = tb.df[tb.df["period"] == period]
        if len(d):
            parts = [f"{name} เป็นบวก {int((d[c] > 0).sum())} จาก {len(d)} ปี"
                     for name, c in (("Momentum", "yr_mom_ic"), ("Low Vol", "yr_lv_ic"))]
            out.append(f"{period}: IC " + ", ".join(parts) + f"; เดือนขาลงรวม {int(d['yr_down'].sum())} เดือน")
    return out


# ----------------------------------------------------------------------------- one month, one stock, one method
PATH_METHODS = ("static", "market_only", "factor_only", "both")
_FNAME = {"mom": "Momentum", "lv": "Low Vol"}


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(v) else v


def month_path(paths: Paths, run_dir, t, sid: str, method: str, cfg) -> dict:
    """Everything the app shows for (month T, stock, method), read from the run's own files and the dev panel.

    Returns plain values (for the screen and for tests) plus a Thai `reason` and `weight_reason`."""
    from src.app_text import MISSING_REASONS

    d = Path(run_dir)
    t = pd.Timestamp(t)
    st_ = pd.read_parquet(d / "market_state.parquet")
    ts = list(st_["date"])
    k = ts.index(t)
    metrics = _load(d / "metrics.json")
    nxt = ts[k + 1] if k + 1 < len(ts) else pd.Timestamp(metrics["period_end"])
    srow = st_.iloc[k]
    fsd = pd.read_parquet(d / "factor_strength.parquet")
    fsd = fsd.set_index("date") if "date" in fsd.columns else fsd
    rs63 = _f(fsd["rs63"].get(t))

    sc_all = pd.read_parquet(d / "scores.parquet", filters=[("date", "==", t)])
    hold = {f: int(sc_all[f"hold_{f}"].sum()) for f in ("mom", "lv")}
    sc = sc_all[sc_all["id"] == sid]
    score = sc.iloc[0].to_dict() if len(sc) else {}
    uni_p = paths.processed / "universe.parquet"
    uni = pd.read_parquet(uni_p, filters=[("date", "==", t)]) if uni_p.exists() else pd.DataFrame(columns=["id"])
    urow = uni[uni["id"] == sid].iloc[0].to_dict() if (uni["id"] == sid).any() else {}

    data = {"p_t21": None, "p_t21_date": None, "p_t252": None, "p_t252_date": None, "n_days": 0}
    trade_date, open_px = None, None
    pdev = paths.processed / "panel_dev.parquet"
    if pdev.exists():
        px = pd.read_parquet(pdev, filters=[("id", "==", sid)], columns=["date", "adj_close", "adj_open"])
        px = px.sort_values("date")
        hist = px[px["date"] <= t].tail(253).reset_index(drop=True)
        data["n_days"] = len(hist)
        if len(hist) == 253:
            data.update(p_t21=float(hist["adj_close"].iloc[-22]), p_t21_date=hist["date"].iloc[-22],
                        p_t252=float(hist["adj_close"].iloc[0]), p_t252_date=hist["date"].iloc[0])
        after = px[px["date"] > t]
        if len(after):
            trade_date, open_px = after["date"].iloc[0], _f(after["adj_open"].iloc[0])
    if trade_date is None:
        cal = paths.processed / "calendar.parquet"
        if cal.exists():
            c = pd.read_parquet(cal)["date"]
            later = c[c > t]
            trade_date = later.iloc[0] if len(later) else None

    w = pd.read_parquet(d / "w_mom.parquet")
    w_mom = _f(w[(w["date"] == t) & (w["method"] == method)]["w_mom"].squeeze()) if len(w) else None
    tg = pd.read_parquet(d / "targets.parquet", filters=[("date", "==", t), ("method", "==", method)])
    hit = tg[tg["id"] == sid]["weight"]
    target_weight = float(hit.iloc[0]) if len(hit) else 0.0
    fills = pd.read_parquet(d / "fills.parquet")
    trades = fills[(fills["method"] == method) & (fills["id"] == sid) & (fills["date"] > t) & (fills["date"] <= nxt)]
    trades = trades[["date", "side", "notional", "price", "cost"]].reset_index(drop=True)
    sr = pd.read_parquet(d / "stock_returns.parquet", filters=[("date", "==", t)])
    srh = sr[sr["id"] == sid]["fwd_ret"]
    stock_ret = _f(srh.iloc[0]) if len(srh) else None
    mr = pd.read_parquet(d / "monthly_returns.parquet")
    base_c = float(cfg.costs_bps.base)
    mm = mr[(mr["date"] == nxt) & (mr["method"] == method) & (mr["cost_bps"] == base_c) & (mr["haircut"] == "base")]
    method_ret = _f(mm["ret"].iloc[0]) if len(mm) else None
    qr = pd.read_parquet(d / "quintile_returns.parquet")
    qm = qr[(qr["date"] == t) & (qr["factor"] == "mom")]
    ew_ret = _f(qm["ew"].iloc[0]) if len(qm) else None

    # ---- why (Thai) ------------------------------------------------------------------------------
    lines = []
    if not score or not bool(score.get("priced")):
        why = urow.get("missing_reason")
        lines.append("ไม่มีราคา ณ วันนั้น จึงไม่ได้ให้คะแนนและไม่ถูกซื้อ"
                     + (f": {MISSING_REASONS.get(why, why)}" if isinstance(why, str) and why else ""))
    else:
        need = {"mom": cfg.factors.momentum.min_obs, "lv": cfg.factors.low_vol.min_obs}
        for f in ("mom", "lv"):
            name = _FNAME[f]
            if not bool(score.get(f"{f}_eligible")):
                lines.append(f"{name}: ข้อมูลไม่พอ (มีผลตอบแทน {int(score.get(f'{f}_n') or 0)} วัน ต้องการ {need[f]}) "
                             "จึงไม่ได้คะแนนจากกฎนี้")
                continue
            q, pct = int(score[f"{f}_q"]), float(score[f"{f}_pct"])
            held = bool(score.get(f"hold_{f}"))
            lines.append(f"{name}: อันดับ {pct:.1f} จาก 100 อยู่กลุ่ม {q} → "
                         + (f"ซื้อเข้าพอร์ต {name}" if held else "ไม่ถูกซื้อเข้าพอร์ตนี้ (ซื้อเฉพาะกลุ่ม 5)"))
        if not (score.get("hold_mom") or score.get("hold_lv")):
            lines.append("สรุป: ไม่ถูกซื้อเดือนนี้ เพราะไม่อยู่กลุ่ม 5 ของกฎใดเลย")
    reason = "\n".join(lines)

    wl = []
    if w_mom is None:
        wl.append("เดือนนี้ทั้งสองกฎมีหุ้นให้คะแนนไม่พอ จึงถือเงินสดทั้งหมด")
    else:
        if method == "static":
            wl.append("static แบ่งเงินครึ่งต่อครึ่งทุกเดือน")
        elif method == "market_only":
            wl.append(f"market_only ดูสภาพตลาด: เดือนนี้ {STATE_DESC.get(srow['state'], srow['state'])}")
        elif method == "factor_only":
            wl.append("factor_only ดู RS63: " + ("ไม่มีค่า จึงใช้กลาง" if rs63 is None else
                      f"{rs63:+.4f} ({'Momentum แรงกว่า' if rs63 > 0 else 'Low Vol แรงกว่า' if rs63 < 0 else 'เท่ากัน'})"))
        else:
            wl.append("both ใช้ค่าเฉลี่ยของ market_only กับ factor_only")
        wl.append(f"ได้สัดส่วนเงิน Momentum {w_mom:.3f} และ Low Vol {1 - w_mom:.3f}")
        parts = []
        if score.get("hold_mom") and hold["mom"]:
            parts.append(f"{w_mom:.3f} ÷ {hold['mom']} (พอร์ต Momentum)")
        if score.get("hold_lv") and hold["lv"]:
            parts.append(f"{1 - w_mom:.3f} ÷ {hold['lv']} (พอร์ต Low Vol)")
        wl.append("น้ำหนักเป้าหมายของหุ้นนี้ = " + (" + ".join(parts) if parts else "0 (ไม่ได้อยู่ในพอร์ตใด)")
                  + f" = {target_weight:.5f}")
    return {
        "run_id": metrics["run_id"], "period": metrics["period"], "cutoff": t, "trade_date": trade_date,
        "month_end": nxt, "method": method, "id": sid, "raw_ticker": urow.get("raw_ticker"),
        "state": srow["state"], "close": _f(srow["close"]), "sma200": _f(srow["sma200"]),
        "vol_pct": _f(srow["vol_pct"]), "rs63": rs63, "data": data, "open_px": open_px,
        "score": score, "n_mom": hold["mom"], "n_lv": hold["lv"], "reason": reason,
        "w_mom": w_mom, "target_weight": target_weight, "weight_reason": "\n".join(wl), "trades": trades,
        "stock_ret": stock_ret, "method_ret": method_ret, "ew_ret": ew_ret, "cost_bps": base_c,
    }
