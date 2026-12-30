"""Gates G0-G4 (CLAUDE.md §2.8, §12). Code decides, from metrics.json only. Missing values fail closed.

Rulings (QUESTIONS.md Q4): G3a must pass in train AND validation; G3b's DSR >= dsr_min must hold in
train AND validation. G4 compares the agent variant with its parent on the pre-declared method
(vs_parent.method, `static` by default).
"""

from __future__ import annotations

import math

from src.weights import DYNAMIC


def _num(x) -> float:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return f


def _gt(x, thr) -> bool:
    f = _num(x)
    return math.isfinite(f) and f > thr


def _ge(x, thr) -> bool:
    f = _num(x)
    return math.isfinite(f) and f >= thr


def _lt(x, thr) -> bool:
    f = _num(x)
    return math.isfinite(f) and f < thr


def _gate(checks: list[tuple[bool, str]]) -> dict:
    return {"pass": all(ok for ok, _ in checks), "reasons": [why for ok, why in checks if not ok],
            "checks": {why: ok for ok, why in checks}}


def g1_gate(cfg, train: dict, validation: dict, factor: str) -> dict:
    t = cfg.gates.t_known
    tr, va = train["factors"][factor], validation["factors"][factor]
    return _gate([
        (_gt(tr["ic"]["mean"], 0), "train: mean IC > 0"),
        (_ge(tr["ic"]["nw_t"], t), f"train: IC Newey-West t >= {t}"),
        (_gt(tr["q5_q1"]["mean"], 0), "train: mean Q5-Q1 > 0"),
        (_ge(tr["q5_q1"]["nw_t"], t), f"train: Q5-Q1 Newey-West t >= {t}"),
        (_gt(va["ic"]["mean"], 0), "validation: mean IC > 0"),
    ])


def g3a_gate(cfg, train: dict, validation: dict) -> dict:
    g = cfg.gates
    checks = []
    for name, m in (("train", train), ("validation", validation)):
        pc = m["primary_contrast"]
        checks += [
            (_lt(pc["p_one_sided"], g.p_state), f"{name}: primary contrast p < {g.p_state}"),
            (_ge(pc["up_months"], g.state_min_months) and _ge(pc["down_months"], g.state_min_months),
             f"{name}: >= {g.state_min_months} months in Up and in Down"),
            (_ge(pc["up_episodes"], g.state_min_episodes) and _ge(pc["down_episodes"], g.state_min_episodes),
             f"{name}: >= {g.state_min_episodes} episodes in Up and in Down"),
        ]
    return _gate(checks)


def g3b_gate(cfg, train: dict, validation: dict, method: str) -> dict:
    g = cfg.gates
    tt = train["timing_value"].get(method, {})
    tv = validation["timing_value"].get(method, {})
    checks = []
    for ref in ("static", "static_matched"):
        a = tt.get(f"vs_{ref}", {})
        checks.append((_gt(a.get("diff"), 0) and _lt(a.get("p_one_sided"), g.p_timing),
                       f"train: beats {ref} with p < {g.p_timing}"))
    for ref in ("static", "static_matched"):
        checks.append((_gt(tv.get(f"vs_{ref}", {}).get("diff"), 0), f"validation: Sharpe difference vs {ref} > 0"))
    for name, m in (("train", train), ("validation", validation)):
        d = m["methods"].get(method, {}).get("dsr", {}).get("dsr")
        checks.append((_ge(d, g.dsr_min), f"{name}: DSR >= {g.dsr_min}"))
    return _gate(checks)


def g4_gate(cfg, variant: dict, review: dict | None) -> dict:
    g = cfg.gates
    vp = variant.get("vs_parent") or {}
    method = vp.get("method", "static")
    halves = vp.get("halves") or []
    d = variant.get("methods", {}).get(method, {}).get("dsr", {}).get("dsr")
    review = review or {}
    out = _gate([
        (bool(variant.get("g0", {}).get("pass")), "G0 passed for the variant run"),
        (_gt(vp.get("diff"), 0) and _lt(vp.get("p_one_sided"), g.p_timing),
         f"validation: net Sharpe vs parent > 0 with p < {g.p_timing}"),
        (len(halves) == 2 and all(_gt(h, 0) for h in halves), "sign holds in both validation halves"),
        (_ge(d, g.dsr_min), f"DSR >= {g.dsr_min}"),
        (review.get("veto") is False, "no reviewer veto"),
    ])
    out["method"] = method
    if review.get("veto"):
        out["veto_reason"] = review.get("reason")
    return out


def evaluate_gates(cfg, train: dict, validation: dict) -> dict:
    out = {
        "train_run_id": train.get("run_id"), "validation_run_id": validation.get("run_id"),
        "G0": _gate([(bool(train["g0"]["pass"]), "train run G0"),
                     (bool(validation["g0"]["pass"]), "validation run G0")]),
        "G1": {f: g1_gate(cfg, train, validation, f) for f in ("mom", "lv")},
        "G3a": g3a_gate(cfg, train, validation),
        "G3b": {m: g3b_gate(cfg, train, validation, m) for m in DYNAMIC},
        "notes": ["G1-G4 failures are research results, not errors.",
                  "French momentum correlation is a diagnostic only and is never gated."],
    }
    return out


def explain(report: dict) -> list[str]:
    """Plain-words summary lines for the CLI and the app."""
    lines = [f"G0 integrity: {'PASS' if report['G0']['pass'] else 'FAIL'}"]
    for f, name in (("mom", "Momentum"), ("lv", "Low Vol")):
        g = report["G1"][f]
        lines.append(f"G1 {name} ranks stocks usefully: {'PASS' if g['pass'] else 'FAIL'}"
                     + ("" if g["pass"] else " - not met: " + "; ".join(g["reasons"])))
    g = report["G3a"]
    lines.append("G3a Momentum differs Down vs Up trend: " + ("PASS" if g["pass"] else "FAIL - not met: "
                                                             + "; ".join(g["reasons"])))
    for m, g in report["G3b"].items():
        lines.append(f"G3b timing value of {m}: " + ("PASS" if g["pass"] else "FAIL - not met: "
                                                    + "; ".join(g["reasons"])))
    if report.get("G4"):
        g = report["G4"]
        lines.append("G4 agent variant" + (" (MOCK AGENT, no LLM called)" if g.get("mock") else "") + ": " + ("PASS" if g["pass"] else "FAIL - not met: " + "; ".join(g["reasons"])))
    return lines


def g5_gate(cfg, cand: dict, dsr) -> dict:
    """G5 (E5, mined factor, train): a new signal needs t >= gates.t_new on IC and Q5-Q1, |rank corr| <=
    mining.max_corr vs MOM, LV and earlier passers (cand["corr"]), the causality check, coverage >=
    mining.min_coverage and DSR >= gates.dsr_min. Missing values fail closed."""
    g, m = cfg.gates, cfg.mining
    t = g.t_new
    corr = cand.get("corr") or {}
    corr_ok = bool(corr) and all(math.isfinite(_num(v)) and abs(_num(v)) <= m.max_corr for v in corr.values())
    return _gate([
        (_gt(cand["ic"]["mean"], 0), "train: mean IC > 0"),
        (_ge(cand["ic"]["nw_t"], t), f"train: IC Newey-West t >= {t}"),
        (_gt(cand["q5_q1"]["mean"], 0), "train: mean Q5-Q1 > 0"),
        (_ge(cand["q5_q1"]["nw_t"], t), f"train: Q5-Q1 Newey-West t >= {t}"),
        (corr_ok, f"|rank corr| <= {m.max_corr} vs MOM, LV and earlier passers"),
        (cand.get("causality") is True, "causality check passed (values at T ignore data after T)"),
        (_ge(cand.get("coverage"), m.min_coverage), f"coverage >= {m.min_coverage}"),
        (_ge(dsr, g.dsr_min), f"DSR >= {g.dsr_min}"),
    ])


def wf_gate(cfg, res: dict) -> dict:
    """WF (E6.1): the walk-forward choice beats static out of sample. Passes when the mean monthly difference
    is > 0, its one-sided block-bootstrap p is < gates.p_timing, and the mean is > 0 in both halves of the
    test years. Missing values fail closed."""
    g = cfg.gates
    halves = res.get("halves") or []
    return _gate([
        (_gt(res.get("mean_diff"), 0), "walk-forward: mean difference vs static > 0"),
        (_lt(res.get("p_one_sided"), g.p_timing), f"walk-forward: p < {g.p_timing}"),
        (len(halves) == 2 and all(_gt(h, 0) for h in halves), "mean difference > 0 in both halves of the test years"),
    ])
