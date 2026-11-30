"""Research report of one session (prereg Addendum E7.3): English, rendered from result files only.

The template holds no number of its own (checked like the agent memo, CLAUDE.md §12 step 4); every figure is
a {{placeholder}} filled from metrics.json, gates.json, survivorship.json, the mining store, the placebo,
confirm and walk-forward results and the post hoc diagnostics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.agent.check_memo import check_rendered, check_template
from src.agent.memo import render

ALLOWED_NUMBERS = {"500"}          # "S&P 500" is the only numeral the template may write itself

REPORT_TEMPLATE = """# Factor research report: session {{session.id}}

Every number in this report is rendered from a result file under the project root; none is typed by hand.
Proposer: {{session.proposer}}. Critic: {{session.critic}}. Analyst: {{session.analyst}}. {{session.mock_note}}

## Question

Can an agent that proposes stock-ranking formulas, with code deciding every verdict, find a signal on
point-in-time S&P 500 members that survives pre-registered gates? Two known factors (Momentum, Low Vol) and
four ways of mixing them are the baseline. The holdout years are sealed and were not read.

## Data and survivorship

- Exits from the index in the development window: {{surv.exits}}; with a price at exit: {{surv.exits_priced}} (exit coverage {{surv.exit_coverage}}; label threshold {{surv.threshold}}).
- Names with prices: {{surv.priced_names}}; names whose prices end inside the window: {{surv.terminated}}.
- Equal-weight universe minus SPY, return per year: train {{surv.gap_train}}, validation {{surv.gap_validation}}.
- Does the stress haircut on delisted names change any reported number? {{surv.stress_changes}}.
- {{surv.label}}

## Baseline and gates

Runs {{baseline.train_run_id}} (train) and {{baseline.validation_run_id}} (validation). {{baseline.reused}}

| | train | validation |
|---|---|---|
| Momentum mean IC (NW t) | {{train.mom_ic}} ({{train.mom_ic_t}}) | {{validation.mom_ic}} ({{validation.mom_ic_t}}) |
| Low Vol mean IC (NW t) | {{train.lv_ic}} ({{train.lv_ic_t}}) | {{validation.lv_ic}} ({{validation.lv_ic_t}}) |
| Momentum Q5−Q1 per month (NW t) | {{train.mom_q5q1}} ({{train.mom_q5q1_t}}) | {{validation.mom_q5q1}} ({{validation.mom_q5q1_t}}) |
| Low Vol Q5−Q1 per month (NW t) | {{train.lv_q5q1}} ({{train.lv_q5q1_t}}) | {{validation.lv_q5q1}} ({{validation.lv_q5q1_t}}) |
| static mix, net Sharpe per year | {{train.static_sharpe}} | {{validation.static_sharpe}} |
| equal-weight universe, Sharpe per year | {{train.ew_sharpe}} | {{validation.ew_sharpe}} |

Gates decided by code: G0 integrity {{gates.G0}}; G1 Momentum {{gates.G1_mom}}; G1 Low Vol {{gates.G1_lv}};
G3a state dependence {{gates.G3a}}; G3b timing value: market_only {{gates.G3b_market_only}}, factor_only
{{gates.G3b_factor_only}}, both {{gates.G3b_both}}.
{{gates.testability}}

## Formulas tried

Mining session {{mine.session}}, {{mine.rounds}} rounds; stopped because: {{mine.stopped}}.
Tried {{mine.n_candidates}}; passed G5 {{mine.n_passed}}; vetoed by the critic before testing {{mine.n_vetoed}}; LLM cost {{mine.spent_usd}} USD.
{{mine.verdict}}

{{mine.table}}

Lessons the analyst wrote after each round:

{{mine.lessons}}

## Placebo controls

{{placebo.g5p}}
Random formulas drawn from the formula language: {{placebo.random_pass}} of {{placebo.random_n}} pass G5 (the pass rate of blind search).

## Validation confirm

{{confirm.sentence}}

{{confirm.table}}

## Walk-forward choice of weighting method

Each year the method with the best net Sharpe so far is held for the next year. Test years {{wf.first_year}} to
{{wf.last_year}}: mean difference from the static mix {{wf.mean_diff}} per month, one-sided p {{wf.p}}; gate WF {{wf.gate}}.
Method chosen per year: {{wf.chosen}}.

## Diagnostics added after the result was seen

These were added after the baseline results had been seen. They are diagnostics, never gates.

- Probabilistic Sharpe ratio of market_only minus static: train {{posthoc.psr_mo_train}}, validation {{posthoc.psr_mo_validation}}.
- Monthly Sharpe that the DSR leg of G3b requires in train: {{posthoc.req_train}}; the static mix has {{posthoc.static_train}} and the equal-weight universe {{posthoc.ew_train}}.
- Ledger trials in train: {{posthoc.n_raw_train}} rows, {{posthoc.n_distinct_train}} distinct.
- Smallest mean IC the train sample could detect (t about two): Momentum {{posthoc.mdi_mom_train}}, Low Vol {{posthoc.mdi_lv_train}}.

## Limitations

- Free price data has no history for most companies that left the index. Results apply to names with data, and
  a comparison of the top and bottom groups is biased against both factors.
- A model that proposes formulas may know how these markets went; its input has no dates or tickers, but prior
  knowledge cannot be ruled out. The clean test is the forward record after the holdout is opened.
- Equal weights, a flat cost per side, monthly rebalancing, no market impact.
- A formula that passes on train and is confirmed once on validation is a candidate, not a conclusion.
"""


class ReportError(Exception):
    pass


# ----------------------------------------------------------------------------- formatting
def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and not math.isfinite(x))


def _f(x, nd: int) -> str:
    return "n/a" if _bad(x) else f"{float(x):.{nd}f}"


def _pct(x, nd: int = 2) -> str:
    return "n/a" if _bad(x) else f"{100 * float(x):.{nd}f}%"


def _pf(ok) -> str:
    return "PASS" if ok else "FAIL"


def _cell(x) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def _load(p) -> dict | None:
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ----------------------------------------------------------------------------- blocks
def survivorship_lines(s: dict | None) -> dict:
    s = s or {}
    gap = s.get("ew_minus_spy_cagr") or {}
    same = s.get("stress_equals_base")
    if s.get("survivor_only"):
        label = (f"Label: {s.get('label', 'not testable on this data')}. It applies to the results of G1 and G5: "
                 "a fail there cannot separate a factor that does not rank from missing losers.")
    else:
        label = "Exit coverage is at or above the threshold; no survivorship label applies."
    return {"exits": str(s.get("exits", "n/a")), "exits_priced": str(s.get("exits_priced", "n/a")),
            "exit_coverage": _f(s.get("exit_coverage"), 3), "threshold": _f(s.get("exit_coverage_min"), 2),
            "priced_names": str(s.get("priced_names", "n/a")), "terminated": str(s.get("terminated", "n/a")),
            "gap_train": _pct(gap.get("train")), "gap_validation": _pct(gap.get("validation")),
            "stress_changes": "n/a" if same is None else ("no" if same else "yes"), "label": label}


def candidates_table(rows: list[dict]) -> str:
    if not rows:
        return "No formula was tested."
    out = ["| formula | family | IC t | Q5−Q1 t | DSR | G5 | not met |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        ok = str(r.get("status")) == "evaluated"
        verdict = _pf(bool(r.get("g5_pass")) is True) if ok else str(r.get("status"))
        why = (r.get("g5_reasons") if ok else r.get("reason")) or ""
        why = "" if _bad(why) else str(why)
        fam = r.get("family")
        fam = "" if _bad(fam) or fam is None else str(fam)
        out.append(f"| `{_cell(r.get('expr'))}` | {fam} | {_f(r.get('ic_t'), 2)} | {_f(r.get('q5q1_t'), 2)} | "
                   f"{_f(r.get('dsr'), 3)} | {verdict} | {_cell(why)} |")
    return "\n".join(out)


def _period(m: dict) -> dict:
    f = m["factors"]
    return {"mom_ic": _f(f["mom"]["ic"]["mean"], 4), "mom_ic_t": _f(f["mom"]["ic"]["nw_t"], 2),
            "lv_ic": _f(f["lv"]["ic"]["mean"], 4), "lv_ic_t": _f(f["lv"]["ic"]["nw_t"], 2),
            "mom_q5q1": _pct(f["mom"]["q5_q1"]["mean"]), "mom_q5q1_t": _f(f["mom"]["q5_q1"]["nw_t"], 2),
            "lv_q5q1": _pct(f["lv"]["q5_q1"]["mean"]), "lv_q5q1_t": _f(f["lv"]["q5_q1"]["nw_t"], 2),
            "static_sharpe": _f(m["methods"]["static"]["net"]["sharpe_ann"], 2),
            "ew_sharpe": _f(m["benchmarks"]["ew"]["gross"]["sharpe_ann"], 2)}


def report_context(cfg, paths, state: dict) -> dict:
    from src.data.survivorship import LABEL_EN
    from src.mining.store import mining_dir, read_session
    from src.runs import list_runs

    steps = state["steps"]
    runs = {r["run_id"]: r for r in list_runs(paths)}
    b = steps["baseline"]["detail"]
    tr, va = runs[b["train_run_id"]], runs[b["validation_run_id"]]
    mt, mv = _load(tr["dir"] / "metrics.json"), _load(va["dir"] / "metrics.json")
    gates = _load(va["dir"] / "gates.json") or {}
    surv = _load(paths.reports / "survivorship.json")
    post = (_load(va["dir"] / "diagnostics_posthoc.json") or {}).get("periods", {})

    mine = steps["mine"]["detail"]
    rows, _ = read_session(mining_dir(paths) / mine["mining_session"])
    lessons_p = Path(paths.runs) / "research" / state["session_id"] / "lessons.md"
    lessons = lessons_p.read_text(encoding="utf-8").strip() if lessons_p.exists() else ""
    n_pass = int(mine["n_passed"])
    verdict = ("No formula passed G5." if n_pass == 0
               else f"{n_pass} formula{'s' if n_pass != 1 else ''} passed G5 on train (all checks, including the "
                    "deflated Sharpe over every formula tried).")

    pl = steps["placebo"]["detail"]
    g5p = pl.get("g5p", [])
    g5p_sentence = ("No formula reached the permutation placebo (G5p), because none passed G5." if not g5p else
                    f"Permutation placebo (G5p): {sum(x['pass'] for x in g5p)} of {len(g5p)} G5 passers have an IC t "
                    "above the highest twentieth of their own shuffled versions.")

    cf = steps["confirm"]
    if cf["status"] == "skipped":
        c_sentence = f"Nothing was taken to the validation period: {cf['detail'].get('reason', '')}"
        c_table = ""
    else:
        res = _load(paths.runs / "mining_confirm" / cf["detail"]["shortlist"] / "result.json") or {"items": []}
        n_ok = sum(bool(i["confirmed"]) for i in res["items"])
        c_sentence = (f"Shortlist {cf['detail']['shortlist']} was frozen and checked on validation once: "
                      f"{n_ok} of {len(res['items'])} confirmed (mean IC and mean Q5−Q1 above zero, overall and in "
                      "each half).")
        c_table = "\n".join(["| formula | validation IC (NW t) | Q5−Q1 per month | confirmed |", "|---|---|---|---|"]
                            + [f"| `{_cell(i['expr'])}` | {_f(i['ic_mean'], 4)} ({_f(i['ic_t'], 2)}) | "
                               f"{_pct(i['q5q1_mean'])} | {'yes' if i['confirmed'] else 'no'} |" for i in res["items"]])

    wfd = steps["walkforward"]["detail"]
    wf = _load(Path(wfd["dir"]) / "result.json") or {}
    years = wf.get("test_years") or []

    def ph(period: str, *keys):
        cur = post.get(period, {})
        for k in keys:
            cur = cur.get(k, {}) if isinstance(cur, dict) else {}
        return None if isinstance(cur, dict) else cur

    g3b = gates.get("G3b", {})
    label = (f"Survivorship label for G1: {LABEL_EN}." if surv and surv.get("survivor_only") else "")
    return {
        "session": {"id": state["session_id"], "proposer": state.get("proposer", "n/a"),
                    "critic": state.get("critic", "n/a"), "analyst": state.get("analyst", "n/a"),
                    "mock_note": ("MOCK: every AI role was a stand-in; no LLM was called "
                                  f"({state.get('why_mock', '')})." if state.get("mock") else "")},
        "surv": survivorship_lines(surv),
        "baseline": {"train_run_id": b["train_run_id"], "validation_run_id": b["validation_run_id"],
                     "reused": ("The pair already existed for this config and snapshot, so no new backtest was run."
                                if b.get("reused") else "The pair was run by this session.")},
        "train": _period(mt), "validation": _period(mv),
        "gates": {"G0": _pf(gates.get("G0", {}).get("pass")), "G1_mom": _pf(gates.get("G1", {}).get("mom", {}).get("pass")),
                  "G1_lv": _pf(gates.get("G1", {}).get("lv", {}).get("pass")), "G3a": _pf(gates.get("G3a", {}).get("pass")),
                  **{f"G3b_{k}": _pf(g3b.get(k, {}).get("pass")) for k in ("market_only", "factor_only", "both")},
                  "testability": label},
        "mine": {"session": mine["mining_session"], "rounds": str(mine["rounds_done"]), "stopped": mine["stopped"],
                 "n_candidates": str(mine["n_candidates"]), "n_passed": str(n_pass), "n_vetoed": str(mine["n_vetoed"]),
                 "spent_usd": _f(mine["spent_usd"], 4), "verdict": verdict, "table": candidates_table(rows),
                 "lessons": lessons or "(none)"},
        "placebo": {"g5p": g5p_sentence, "random_pass": str(pl["random"]["n_g5_pass"]),
                    "random_n": str(pl["random"]["n"])},
        "confirm": {"sentence": c_sentence, "table": c_table},
        "wf": {"first_year": years[0] if years else "n/a", "last_year": years[-1] if years else "n/a",
               "mean_diff": _pct(wf.get("mean_diff"), 3), "p": _f(wf.get("p_one_sided"), 3),
               "gate": _pf(wfd.get("pass")),
               "chosen": ", ".join(f"{y} {wf['chosen'][y]}" for y in years) if years else "n/a"},
        "posthoc": {"psr_mo_train": _f(ph("train", "psr_active_vs_static", "market_only"), 3),
                    "psr_mo_validation": _f(ph("validation", "psr_active_vs_static", "market_only"), 3),
                    "req_train": _f(ph("train", "required_sharpe_m_for_dsr"), 4),
                    "static_train": _f(ph("train", "static_sharpe_m"), 4), "ew_train": _f(ph("train", "ew_sharpe_m"), 4),
                    "n_raw_train": str(ph("train", "n_trials_raw")), "n_distinct_train": str(ph("train", "n_trials_distinct")),
                    "mdi_mom_train": _f(ph("train", "min_detectable_ic", "mom"), 4),
                    "mdi_lv_train": _f(ph("train", "min_detectable_ic", "lv"), 4)},
    }


def write_report(cfg, paths, session_dir) -> Path:
    """Render <session>/report.md. Raises ReportError when the template carries a number of its own or a
    placeholder stays unresolved."""
    d = Path(session_dir)
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    problems = check_template(REPORT_TEMPLATE, allowed=ALLOWED_NUMBERS)
    text = render(REPORT_TEMPLATE, report_context(cfg, paths, state))
    problems += check_rendered(text)
    if problems:
        raise ReportError("report rejected: " + "; ".join(problems))
    p = d / "report.md"
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text if text.endswith("\n") else text + "\n")
    return p
