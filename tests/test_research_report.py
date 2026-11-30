"""E7 research report: every number comes from a result file; the template has no numbers of its own."""

import json
import re

import pandas as pd
import pytest

from src.agent.check_memo import check_rendered, check_template
from src.research.loop import run_research
from src.research.report import (
    ALLOWED_NUMBERS,
    REPORT_TEMPLATE,
    candidates_table,
    survivorship_lines,
    write_report,
)
from tests.test_research_loop import _roles

QUIET = lambda *_: None  # noqa: E731


@pytest.fixture(scope="module")
def session(fx_pair, fx_cfg):
    paths, tr, va = fx_pair
    d = run_research(fx_cfg, paths, {}, roles=_roles(["ts_max(ret, 9) - ts_max(ret, 12)", "ts_rank(adj_low, 8)"]),
                     log=QUIET)
    return paths, tr, va, d


def _line(text: str, start: str) -> str:
    hits = [x for x in text.splitlines() if x.startswith(start)]
    assert len(hits) == 1, (start, hits)
    return hits[0]


def test_report_numbers_equal_their_source_files(session):
    paths, tr, va, d = session
    text = (d / "report.md").read_text(encoding="utf-8")
    mt = json.loads((tr["dir"] / "metrics.json").read_text(encoding="utf-8"))
    mv = json.loads((va["dir"] / "metrics.json").read_text(encoding="utf-8"))
    row = _line(text, "| Momentum mean IC (NW t) |")
    assert f"{mt['factors']['mom']['ic']['mean']:.4f} ({mt['factors']['mom']['ic']['nw_t']:.2f})" in row
    assert f"{mv['factors']['mom']['ic']['mean']:.4f} ({mv['factors']['mom']['ic']['nw_t']:.2f})" in row
    surv = json.loads((paths.reports / "survivorship.json").read_text(encoding="utf-8"))
    assert f"exit coverage {surv['exit_coverage']:.3f}" in text and f": {surv['exits']};" in _line(text, "- Exits")
    cands = pd.read_csv(paths.runs / "mining" / json.loads((d / "state.json").read_text("utf-8"))["mining_session"]
                        / "candidates.csv")
    tried = _line(text, "Tried ")
    assert f"Tried {len(cands)};" in tried and f"passed G5 {int(cands['g5_pass'].astype(bool).sum())};" in tried
    wf = json.loads((paths.runs / "walkforward" / f"{tr['run_id']}__{va['run_id']}" / "result.json")
                    .read_text(encoding="utf-8"))
    assert f"{100 * wf['mean_diff']:.3f}% per month" in text and f"one-sided p {wf['p_one_sided']:.3f}" in text
    ph = json.loads((va["dir"] / "diagnostics_posthoc.json").read_text(encoding="utf-8"))
    assert f"{ph['periods']['train']['required_sharpe_m_for_dsr']:.4f}" in text
    assert "added after the result was seen" in text


def test_report_has_no_unresolved_placeholder_and_lists_every_formula(session):
    _paths, _tr, _va, d = session
    text = (d / "report.md").read_text(encoding="utf-8")
    assert check_rendered(text) == [] and "n/a" not in _line(text, "| Momentum mean IC (NW t) |")
    assert "ts_max(ret, 9) - ts_max(ret, 12)" in text and "ts_rank(adj_low, 8)" in text
    for h in ("## Question", "## Data and survivorship", "## Baseline and gates", "## Formulas tried",
              "## Placebo controls", "## Validation confirm", "## Walk-forward", "## Diagnostics added after",
              "## Limitations"):
        assert h in text, h


def test_template_has_no_stray_numbers():
    assert check_template(REPORT_TEMPLATE, allowed=ALLOWED_NUMBERS) == []
    assert check_template(REPORT_TEMPLATE + " Sharpe 1.25", allowed=ALLOWED_NUMBERS) != []


def test_report_says_none_passed_when_none_did(session):
    _paths, _tr, _va, d = session
    text = (d / "report.md").read_text(encoding="utf-8")
    assert "No formula passed G5" in text and "Nothing was taken to the validation period" in text


def test_survivor_only_label_appears_in_the_report():
    base = {"exits": 40, "exits_priced": 10, "exit_coverage": 0.25, "exit_coverage_min": 0.8, "priced_names": 70,
            "terminated": 1, "ew_minus_spy_cagr": {"train": 0.05, "validation": 0.01}, "stress_equals_base": True,
            "label": "not testable on this data: prices of names that left the index are missing"}
    flagged = survivorship_lines({**base, "survivor_only": True})
    assert "not testable on this data" in flagged["label"] and "G1 and G5" in flagged["label"]
    assert survivorship_lines({**base, "survivor_only": False})["label"].startswith("Exit coverage is at or above")
    assert flagged["exit_coverage"] == "0.250" and flagged["gap_train"] == "5.00%" and flagged["stress_changes"] == "no"


def test_candidates_table_formats_rows_from_the_store():
    rows = [{"expr": "-ts_sum(ret, 21)", "family": "reversal", "status": "evaluated", "ic_t": 3.456, "q5q1_t": 3.2,
             "dsr": 0.991, "g5_pass": True, "g5_reasons": "", "reason": ""},
            {"expr": "rank(adj_close)", "family": "trend", "status": "rejected", "ic_t": None, "q5q1_t": None,
             "dsr": None, "g5_pass": False, "g5_reasons": "", "reason": "unit: rank needs a unitless input"}]
    t = candidates_table(rows)
    assert "| `-ts_sum(ret, 21)` | reversal | 3.46 | 3.20 | 0.991 | PASS |" in t
    assert "| `rank(adj_close)` | trend | n/a | n/a | n/a | rejected | unit: rank needs a unitless input |" in t
    assert candidates_table([]) == "No formula was tested."


def test_report_is_rewritten_identically(session, fx_cfg):
    paths, _tr, _va, d = session
    before = (d / "report.md").read_bytes()
    write_report(fx_cfg, paths, d)
    assert (d / "report.md").read_bytes() == before and not re.search(rb"\r\n", before)
