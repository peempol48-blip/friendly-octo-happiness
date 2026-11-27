"""Crafted metrics give the expected pass/fail (CLAUDE.md §12)."""

import copy

import pytest

from src.gates import evaluate_gates, g4_gate


def _perf(s):
    return {"sharpe_m": s}


def _method(dsr=0.99, sharpe=0.3):
    return {"net": _perf(sharpe), "dsr": {"dsr": dsr}, "investable": True}


def _metrics(period, ic_t=3.0, q_t=3.0, ic_mean=0.03, q_mean=0.01, p_state=0.01, up_m=60, dn_m=30, up_e=5,
             dn_e=4, p_timing=0.05, diff=0.1, dsr=0.99, g0=True):
    methods = {m: _method(dsr) for m in ("static", "market_only", "factor_only", "both", "static_matched_market_only",
                                         "static_matched_factor_only", "static_matched_both")}
    tv = {d: {"vs_static": {"diff": diff, "p_one_sided": p_timing},
              "vs_static_matched": {"diff": diff, "p_one_sided": p_timing}}
          for d in ("market_only", "factor_only", "both")}
    fac = {"ic": {"mean": ic_mean, "nw_t": ic_t}, "q5_q1": {"mean": q_mean, "nw_t": q_t}}
    return {"run_id": f"r-{period}", "period": period, "g0": {"pass": g0, "checks": {}},
            "factors": {"mom": copy.deepcopy(fac), "lv": copy.deepcopy(fac)},
            "primary_contrast": {"diff": 0.01, "p_one_sided": p_state, "up_months": up_m, "down_months": dn_m,
                                 "up_episodes": up_e, "down_episodes": dn_e},
            "methods": methods, "timing_value": tv}


@pytest.fixture
def cfg(fx_cfg):
    return fx_cfg


def test_all_pass(cfg):
    g = evaluate_gates(cfg, _metrics("train"), _metrics("validation"))
    assert g["G0"]["pass"] and g["G1"]["mom"]["pass"] and g["G3a"]["pass"]
    assert all(g["G3b"][m]["pass"] for m in ("market_only", "factor_only", "both"))


def test_g0_fails_if_either_run_fails(cfg):
    g = evaluate_gates(cfg, _metrics("train"), _metrics("validation", g0=False))
    assert not g["G0"]["pass"]


def test_g1_thresholds(cfg):
    assert not evaluate_gates(cfg, _metrics("train", ic_t=1.99), _metrics("validation"))["G1"]["mom"]["pass"]
    assert not evaluate_gates(cfg, _metrics("train", q_mean=-0.01), _metrics("validation"))["G1"]["lv"]["pass"]
    assert not evaluate_gates(cfg, _metrics("train"), _metrics("validation", ic_mean=-0.001))["G1"]["mom"]["pass"]
    # validation only needs IC > 0, not t >= 2
    assert evaluate_gates(cfg, _metrics("train"), _metrics("validation", ic_t=0.5, q_t=0.1))["G1"]["mom"]["pass"]
    assert evaluate_gates(cfg, _metrics("train", ic_t=2.0, q_t=2.0), _metrics("validation"))["G1"]["mom"]["pass"]


def test_g3a_needs_p_months_episodes_in_both_periods(cfg):
    ok_t, ok_v = _metrics("train"), _metrics("validation")
    assert evaluate_gates(cfg, ok_t, ok_v)["G3a"]["pass"]
    assert not evaluate_gates(cfg, _metrics("train", p_state=0.05), ok_v)["G3a"]["pass"]
    assert not evaluate_gates(cfg, ok_t, _metrics("validation", dn_m=23))["G3a"]["pass"]
    assert not evaluate_gates(cfg, ok_t, _metrics("validation", dn_e=2))["G3a"]["pass"]


def test_g3b_rules(cfg):
    ok_t, ok_v = _metrics("train"), _metrics("validation")
    assert not evaluate_gates(cfg, _metrics("train", p_timing=0.10), ok_v)["G3b"]["both"]["pass"]
    assert not evaluate_gates(cfg, ok_t, _metrics("validation", diff=-0.01))["G3b"]["both"]["pass"]
    assert not evaluate_gates(cfg, ok_t, _metrics("validation", dsr=0.94))["G3b"]["both"]["pass"]
    t = _metrics("train")
    t["timing_value"]["both"]["vs_static_matched"]["p_one_sided"] = 0.2
    g = evaluate_gates(cfg, t, ok_v)
    assert not g["G3b"]["both"]["pass"] and g["G3b"]["market_only"]["pass"]
    assert g["G3b"]["both"]["reasons"]


def test_missing_values_fail_closed(cfg):
    t = _metrics("train")
    t["factors"]["mom"]["ic"]["nw_t"] = None
    assert not evaluate_gates(cfg, t, _metrics("validation"))["G1"]["mom"]["pass"]


def _variant(diff=0.1, p=0.05, h1=0.1, h2=0.1, dsr=0.99):
    return {"run_id": "v", "g0": {"pass": True},
            "vs_parent": {"method": "static", "diff": diff, "p_one_sided": p, "halves": [h1, h2]},
            "methods": {"static": _method(dsr)}}


def test_g4(cfg):
    assert g4_gate(cfg, _variant(), review={"veto": False})["pass"]
    assert not g4_gate(cfg, _variant(p=0.10), review={"veto": False})["pass"]
    assert not g4_gate(cfg, _variant(h2=-0.01), review={"veto": False})["pass"]
    assert not g4_gate(cfg, _variant(dsr=0.5), review={"veto": False})["pass"]
    assert not g4_gate(cfg, _variant(), review={"veto": True, "reason": "overclaim"})["pass"]
    assert not g4_gate(cfg, _variant(diff=-0.1, p=0.01), review={"veto": False})["pass"]
