"""E5 pipeline: parse -> validate -> dedupe -> score on train -> G5 -> ledger + store (design §5.2-5.4).

Every formula handed in is one ledger trial (experiment_type=mined_factor, period=train), including the
ones rejected before scoring (parse error, limits, duplicate), so the DSR's N counts every attempt.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from src.config import config_hash
from src.engine import load_dev_data
from src.eval.robust import dsr_for_series
from src.gates import g5_gate
from src.ledger import append_rows, sharpes_matching, trials_matching
from src.manifest import git_info, utc_now
from src.mining.dsl import FIELDS, DSLError, ast_hash, canonical, complexity, parse, validate
from src.mining.score import ScoreContext, build_context, factor_values, score_candidate
from src.mining.store import (
    load_candidates,
    new_session,
    passed,
    read_session,
    save_candidates,
    save_series,
    update_session,
)

EXPERIMENT = "mined_factor"
METHOD = "factor_active"


class MiningError(Exception):
    pass


def check_panel_fields(md) -> None:
    cols = set(md.panel._long.columns)
    missing = [f for f in FIELDS if f != "ret" and f not in cols]
    if missing:
        raise MiningError(f"the processed panel lacks {', '.join(missing)}; re-run `build` (no download needed)")


def _seed(cfg, h: str) -> int:
    return int(cfg.seed) + int(h[:8], 16) % 1_000_003


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def prepare(cfg, paths, log=print) -> ScoreContext:
    md = load_dev_data(cfg, paths)
    check_panel_fields(md)
    log("preparing the train period (signals, forward returns, EW benchmark) ...")
    return build_context(md, cfg, "train")


def evaluate_expressions(cfg, paths, items: list[dict], actor: str, log=print, session_dir=None,
                         kind: str = "eval", ctx: ScoreContext | None = None) -> pd.DataFrame:
    """Evaluate formulas on train. items: dicts with expr, hypothesis, rationale, source (+ round,
    llm_cost_usd). Returns this call's candidate rows; .attrs["session_dir"] is the store folder."""
    snapshot = cfg.data.snapshot_id
    ctx = ctx or prepare(cfg, paths, log)
    chash = config_hash(cfg)
    commit, _ = git_info(paths.repo)
    if session_dir is None:
        session_dir = new_session(paths, kind, {"snapshot_id": snapshot, "config_hash": chash, "git_commit": commit,
                                                "actor": actor, "period": "train"})
    sid = session_dir.name
    rows, frames = read_session(session_dir)

    prior = load_candidates(paths, snapshot)
    seen = {}
    for r in prior.itertuples():
        if isinstance(r.hash, str) and r.hash and r.hash not in seen:
            seen[r.hash] = r.expr
    others = {}
    for r in passed(paths, snapshot, cfg.mining).itertuples():
        others[r.hash] = factor_values(ctx, parse(r.expr))

    out = []
    for item in items:
        expr = str(item.get("expr", "") or "").strip()
        row = {"session_id": sid, "idx": len(rows), "created_utc": utc_now(), "snapshot_id": snapshot,
               "period": "train", "actor": actor, "source": item.get("source", actor), "round": item.get("round"),
               "expr": expr, "hypothesis": item.get("hypothesis", ""), "rationale": item.get("rationale", ""),
               "llm_cost_usd": item.get("llm_cost_usd"), "family": item.get("family", ""), "g5_pass": False, "g5_reasons": ""}
        h, sc, ledger_status, sharpe_net, sharpe_gross, n_months = None, None, "rejected", None, None, None
        try:
            node = parse(expr)
            validate(node, cfg.mining)
            h = ast_hash(node)
            row.update({"canonical": canonical(node), "hash": h,
                        **{k: v for k, v in complexity(node).items() if k in ("length", "depth", "n_consts",
                                                                             "max_window", "history")}})
            if h in seen:
                raise DSLError(f"duplicate of an earlier formula: {seen[h]}")
            seen[h] = expr
        except DSLError as e:
            row.update({"status": "rejected", "reason": str(e)})
        else:
            try:
                vals = factor_values(ctx, node)
                sc = score_candidate(ctx, node, _seed(cfg, h), others=others, values=vals)
            except Exception as e:  # noqa: BLE001 - any failure is still a ledgered trial
                row.update({"status": "error", "reason": f"{type(e).__name__}: {e}"})
                ledger_status = "invalid"
            else:
                sharpe_net, sharpe_gross = sc["active"]["sharpe_m"], sc["active"]["gross_sharpe_m"]
                n_months = sc["active"]["n"]
                n_prev = trials_matching(paths.ledger, "train", EXPERIMENT)[0]
                srs = sharpes_matching(paths.ledger, "train", EXPERIMENT)
                if math.isfinite(sharpe_net):
                    srs = srs + [sharpe_net]
                var = float(np.var(srs, ddof=1)) if len(srs) >= 2 else float("nan")
                dsr = dsr_for_series(sc["series"]["active"].values, n_prev + 1, var)
                g = g5_gate(cfg, sc, dsr["dsr"])
                pc = [abs(_f(sc["corr"][o])) for o in others]
                row.update({
                    "status": "evaluated", "reason": "",
                    "ic_mean": sc["ic"]["mean"], "ic_t": sc["ic"]["nw_t"], "icir": sc["ic"]["icir"], "ic_n": sc["ic"]["n"],
                    "q5q1_mean": sc["q5_q1"]["mean"], "q5q1_t": sc["q5_q1"]["nw_t"], "q5q1_n": sc["q5_q1"]["n"],
                    **{f"q{k}": sc["quintiles"][f"Q{k}"] for k in range(1, 6)},
                    "active_sharpe_m": sharpe_net, "active_gross_sharpe_m": sharpe_gross,
                    "active_mean": sc["active"]["mean"], "active_n": n_months,
                    "corr_mom": sc["corr"]["mom"], "corr_lv": sc["corr"]["lv"],
                    "corr_passed_max": max(pc) if pc else float("nan"),
                    "coverage": sc["coverage"], "turnover": sc["turnover"], "causality": sc["causality"],
                    "dsr": dsr["dsr"], "dsr_n": dsr["n_trials"], "g5_pass": bool(g["pass"]),
                    "g5_reasons": "; ".join(g["reasons"]),
                })
                ledger_status = "valid"
                ser = sc["series"][["date", "n", "coverage", "ic", "q5_q1", "active", "active_gross"]].copy()
                ser.insert(0, "hash", h)
                ser.insert(0, "session_id", sid)
                frames.append(ser)
                if g["pass"]:
                    others[h] = vals
        if row["status"] == "evaluated":
            notes = "G5 PASS" if row["g5_pass"] else "G5 FAIL: " + row["g5_reasons"]
        else:
            notes = f"{row['status']}: {row['reason']}"
        append_rows(paths.ledger, [{
            "run_id": f"{sid}_c{row['idx']:03d}", "created_utc": row["created_utc"], "git_commit": commit,
            "config_hash": chash, "snapshot_id": snapshot, "period": "train", "actor": actor,
            "experiment_type": EXPERIMENT, "params_json": json.dumps({"expr": expr, "hash": h}, sort_keys=True),
            "parent_run_id": "", "method": METHOD, "cost_bps": cfg.costs_bps.base, "haircut": "base",
            "net_sharpe_m": sharpe_net, "gross_sharpe_m": sharpe_gross, "n_months": n_months,
            "status": ledger_status, "llm_cost_usd": item.get("llm_cost_usd"), "notes": notes,
        }])
        rows.append(row)
        out.append(row)
        save_candidates(session_dir, rows)
        save_series(session_dir, frames)
        log(f"[{row['status']}] {expr}: " + (("G5 PASS" if row["g5_pass"] else "G5 FAIL")
                                            + f" (IC t {_f(row.get('ic_t')):.2f}, Q5-Q1 t {_f(row.get('q5q1_t')):.2f}, "
                                              f"DSR {_f(row.get('dsr')):.3f})"
                                            if row["status"] == "evaluated" else row["reason"]))
    update_session(session_dir, n_candidates=len(rows), n_passed=int(sum(bool(r.get("g5_pass")) for r in rows)),
                   updated_utc=utc_now())
    df = pd.DataFrame(out)
    df.attrs["session_dir"] = session_dir
    return df
