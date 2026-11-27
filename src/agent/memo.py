"""Agent memo (CLAUDE.md §12 step 4): a fixed template whose numbers are all {{placeholders}}
rendered from metrics.json. The proposal's question and hypothesis are inserted as text first, so
check_memo sees any number the agent wrote itself."""

from __future__ import annotations

import math

from src.agent.check_memo import PLACEHOLDER

MEMO_TEMPLATE = """# Agent experiment memo

**Source:** {{agent.source}}
**Parent run:** {{parent.run_id}}
**Variant run:** {{variant.run_id}}
**The one changed rule:** {{agent.rule}}

## Question
{{proposal.question}}

## Hypothesis
{{proposal.hypothesis}}

## Result on the validation period (method: static, base cost and haircut)
- Cost saved: {{agent.cost_saved_bps_per_year}} bps per year (cost drag: parent {{parent.cost_drag_bps}}, variant {{variant.cost_drag_bps}} bps per year).
- Gross return given up: {{agent.gross_return_given_up_pct}} percentage points of gross CAGR (parent {{parent.gross_cagr_pct}}, variant {{variant.gross_cagr_pct}}).
- Net result: annualised net Sharpe {{variant.net_sharpe}} against {{parent.net_sharpe}} for the parent (difference {{agent.net_sharpe_diff_ann}}, one-sided bootstrap p {{agent.p_one_sided}}); net CAGR {{variant.net_cagr_pct}} against {{parent.net_cagr_pct}}.
- Validation halves: first half Sharpe difference {{agent.half1}}, second half {{agent.half2}}.
- Turnover per rebalance: parent {{parent.turnover}}, variant {{variant.turnover}}.
- Deflated Sharpe ratio of the variant: {{variant.dsr}}.
- Gate G4 before review (decided by code): {{gates.G4_before_review}}.

## Caveats
- One experiment on one validation period; the holdout has not been opened.
- Free price data omits most delisted stocks, so results apply only to names with data.
- The proposing model may carry prior knowledge of these markets.
- A reviewer may veto this memo; a veto cannot turn a failed gate into a pass.
"""


def fill_text_fields(template: str, proposal: dict) -> str:
    return (template.replace("{{proposal.question}}", proposal["question"].strip())
            .replace("{{proposal.hypothesis}}", proposal["hypothesis"].strip()))


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    if isinstance(v, str):
        return v
    return {"sharpe": f"{v:.2f}", "bps": f"{v:.1f}", "pct": f"{v:.2f}%", "pp": f"{v:.2f}", "p": f"{v:.3f}",
            "to": f"{v:.3f}", "dsr": f"{v:.3f}"}[kind]


def memo_context(proposal: dict, parent: dict, variant: dict, g4_pre: dict, source: str) -> dict:
    m = variant["vs_parent"]["method"]
    pm, vm = parent["methods"][m], variant["methods"][m]
    vp = variant["vs_parent"]
    halves = vp.get("halves") or [None, None]
    exp = proposal["experiment"]
    rule = f"{exp['type']} with " + ", ".join(f"{k} = {v:g}" for k, v in exp["params"].items())

    def pct(x):
        return None if x is None else 100 * x

    return {
        "agent": {"source": source, "rule": rule,
                  "cost_saved_bps_per_year": _fmt((pm["cost_drag_annual"] - vm["cost_drag_annual"]) * 1e4, "bps"),
                  "gross_return_given_up_pct": _fmt(100 * (pm["gross"]["cagr"] - vm["gross"]["cagr"]), "pp"),
                  "net_sharpe_diff_ann": _fmt(vm["net"]["sharpe_ann"] - pm["net"]["sharpe_ann"], "sharpe"),
                  "p_one_sided": _fmt(vp.get("p_one_sided"), "p"),
                  "half1": _fmt(None if halves[0] is None else halves[0] * math.sqrt(12), "sharpe"),
                  "half2": _fmt(None if halves[1] is None else halves[1] * math.sqrt(12), "sharpe")},
        "parent": {"run_id": parent["run_id"], "cost_drag_bps": _fmt(pm["cost_drag_annual"] * 1e4, "bps"),
                   "gross_cagr_pct": _fmt(pct(pm["gross"]["cagr"]), "pct"),
                   "net_cagr_pct": _fmt(pct(pm["net"]["cagr"]), "pct"),
                   "net_sharpe": _fmt(pm["net"]["sharpe_ann"], "sharpe"),
                   "turnover": _fmt(pm["turnover_per_rebalance"], "to")},
        "variant": {"run_id": variant["run_id"], "cost_drag_bps": _fmt(vm["cost_drag_annual"] * 1e4, "bps"),
                    "gross_cagr_pct": _fmt(pct(vm["gross"]["cagr"]), "pct"),
                    "net_cagr_pct": _fmt(pct(vm["net"]["cagr"]), "pct"),
                    "net_sharpe": _fmt(vm["net"]["sharpe_ann"], "sharpe"),
                    "turnover": _fmt(vm["turnover_per_rebalance"], "to"),
                    "dsr": _fmt(vm.get("dsr", {}).get("dsr"), "dsr")},
        "gates": {"G4_before_review": "PASS" if g4_pre.get("pass") else "FAIL"},
    }


def render(template: str, ctx: dict) -> str:
    def look(match):
        key = match.group(0)[2:-2].strip()
        cur = ctx
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return match.group(0)  # leave unresolved; check_rendered rejects it
            cur = cur[part]
        return str(cur)

    return PLACEHOLDER.sub(look, template)

