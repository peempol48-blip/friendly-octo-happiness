"""Agent input (CLAUDE.md §12 step 1): aggregated train + validation tables only.

No tickers, no prices, no dates (episodes are labelled E01, E02, ...; subperiods are 'half 1/2'),
and nothing from the holdout.
"""

from __future__ import annotations

from src.agent.registry import DESCRIPTIONS


def _r(x, k=4):
    return None if x is None else round(float(x), k)


def _period_block(m: dict) -> dict:
    fac = {f: {"ic_mean": _r(v["ic"]["mean"]), "ic_nw_t": _r(v["ic"]["nw_t"], 2), "icir": _r(v["ic"]["icir"], 2),
               "q5_q1_mean": _r(v["q5_q1"]["mean"]), "q5_q1_nw_t": _r(v["q5_q1"]["nw_t"], 2),
               "quintile_means": {q: _r(x) for q, x in v["quintiles"].items()}}
           for f, v in m["factors"].items()}
    states = [{"factor": r["factor"], "state": r["state"], "mean_q5_q1": _r(r["mean"]), "t": _r(r["t"], 2),
               "months": r["months"], "episodes": [f"E{i:02d}" for i in range(1, int(r["episodes"]) + 1)],
               "insufficient": r["insufficient"]} for r in m["state_table"]]
    meth = {k: {"investable": v["investable"], "avg_w_mom": _r(v["avg_w_mom"], 3),
                "net_sharpe_ann": _r(v["net"]["sharpe_ann"], 3), "gross_sharpe_ann": _r(v["gross"]["sharpe_ann"], 3),
                "net_cagr": _r(v["net"]["cagr"]), "max_dd": _r(v["net"]["max_dd"]),
                "turnover_per_rebalance": _r(v["turnover_per_rebalance"], 3),
                "cost_drag_annual": _r(v["cost_drag_annual"], 5), "break_even_bps": _r(v["break_even_bps"], 1)}
            for k, v in m["methods"].items()}
    tv = {d: {ref: {"sharpe_diff_m": _r(t.get("diff")), "p_one_sided": _r(t.get("p_one_sided"), 3)}
              for ref, t in refs.items()} for d, refs in m["timing_value"].items()}
    pc = m["primary_contrast"]
    return {"months": m["n_months"], "factors": fac, "state_table": states,
            "primary_contrast": {"diff_up_minus_down": _r(pc["diff"]), "p_one_sided": _r(pc["p_one_sided"], 3),
                                 "up_months": pc["up_months"], "down_months": pc["down_months"]},
            "methods": meth, "timing_value": tv,
            "quarters_where_both_lost_to_factor_only": len(m["both_worse_than_factor_only_quarters"]),
            "subperiods": [{"label": f"half {i + 1}",
                            **{k: _r(v) for k, v in s.items() if k not in ("start", "end")}}
                           for i, s in enumerate(m["diagnostics"]["subperiods"])]}


def build_agent_input(train: dict, validation: dict, registry: dict) -> dict:
    if validation["period"] != "validation" or train["period"] != "train":
        raise ValueError("agent input needs one train and one validation run")
    return {
        "parent_run_id": validation["run_id"],
        "task": ("Propose ONE experiment that changes ONE rule of the parent run. Choose only from the registry. "
                 "It will be run on the validation period and judged by gate G4 (net Sharpe vs parent > 0 with "
                 "p < 0.10, same sign in both validation halves, DSR >= 0.95, no reviewer veto)."),
        "registry": {k: {"values": list(v), "description": DESCRIPTIONS.get(k, "")} for k, v in registry.items()},
        "train": _period_block(train),
        "validation": _period_block(validation),
        "notes": ["Costs: 7 bps per side.", "static_matched_* are attribution benchmarks, not investable.",
                  "Data: point-in-time S&P 500 members with free price data; delisted names are missing."],
    }
