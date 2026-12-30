"""E5 confirm on validation (design §5.6): freeze the G5 shortlist by hash, then evaluate it once.

The shortlist is the G5 passers of this snapshot that still have DSR >= gates.dsr_min when N is the number
of mined_factor trials *now* (later trials raise the bar for earlier passers), best IC t first, at most
mining.shortlist_max. A shortlist hash is confirmed once: a second confirm of the same hash is refused.
Results go to runs/mining_confirm/<hash>/, outside the miner's store, and are never shown to the miner.
A formula is confirmed when validation mean IC > 0 and mean Q5-Q1 > 0, and both stay > 0 in each half
(evaluation.subperiods.validation).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import config_hash
from src.engine import load_dev_data
from src.eval.metrics import clean
from src.eval.robust import dsr_for_series
from src.ledger import append_rows, sharpes_matching, trials_matching
from src.manifest import git_info, sha256_bytes, utc_now, write_json
from src.mining.dsl import parse
from src.mining.pipeline import EXPERIMENT, METHOD, MiningError, _seed, check_panel_fields
from src.mining.score import build_context, score_candidate
from src.mining.store import load_series, passed

CONFIRM = "mined_factor_confirm"


class ConfirmRefused(Exception):
    pass


def confirm_dir(paths) -> Path:
    return paths.runs / "mining_confirm"


def freeze_shortlist(paths, cfg, snapshot_id: str) -> dict:
    p = passed(paths, snapshot_id, cfg.mining)
    if p.empty:
        raise MiningError("no formula has passed G5 on this snapshot; nothing to confirm")
    from src.mining.placebo import g5p_pass
    from src.runs import data_fingerprint

    verdicts = {h: g5p_pass(paths, snapshot_id, h) for h in p["hash"]}
    p = p[p["hash"].map(lambda h: verdicts[h] is True)]
    if p.empty:
        missing = sum(v is None for v in verdicts.values())
        raise MiningError("no G5 passer has passed G5p (the permutation placebo of prereg Addendum E6.2): "
                          f"{missing} not yet computed, {len(verdicts) - missing} failed; run `mine placebo` first")
    n = trials_matching(paths.ledger, "train", EXPERIMENT)[0]
    srs = sharpes_matching(paths.ledger, "train", EXPERIMENT)
    var = float(np.var(srs, ddof=1)) if len(srs) >= 2 else float("nan")
    ser = load_series(paths, p["hash"])
    items, dropped = [], []
    for r in p.itertuples():
        s = ser[(ser["hash"] == r.hash) & (ser["session_id"] == r.session_id)].sort_values("date")["active"]
        dsr_now = dsr_for_series(s.to_numpy(float), n, var)["dsr"]
        it = {"hash": r.hash, "expr": r.expr, "ic_t_train": float(r.ic_t), "dsr_train_now": dsr_now}
        (items if np.isfinite(dsr_now) and dsr_now >= cfg.gates.dsr_min else dropped).append(it)
    if not items:
        raise MiningError(f"no G5 passer still has DSR >= {cfg.gates.dsr_min} with N = {n} trials; nothing to confirm")
    items = sorted(items, key=lambda i: (-i["ic_t_train"], i["hash"]))[: cfg.mining.shortlist_max]
    data = data_fingerprint(paths)
    key = json.dumps({"snapshot_id": snapshot_id, "data_hash": data, "hashes": sorted(i["hash"] for i in items)}, sort_keys=True)
    return {"hash": sha256_bytes(key.encode())[:16], "snapshot_id": snapshot_id, "data_hash": data, "n_trials_train": n,
            "items": items, "dropped_by_dsr": dropped}


def _half_stats(series: pd.DataFrame, month_end: pd.Series, halves) -> tuple[list, list]:
    ic, qq = [], []
    for a, b in halves:
        m = (month_end >= pd.Timestamp(a)) & (month_end <= pd.Timestamp(b))
        ic.append(float(series.loc[m, "ic"].mean()))
        qq.append(float(series.loc[m, "q5_q1"].mean()))
    return ic, qq


def confirm(cfg, paths, md=None, log=print) -> dict:
    snap = cfg.data.snapshot_id
    sl = freeze_shortlist(paths, cfg, snap)
    d = confirm_dir(paths) / sl["hash"]
    if (d / "result.json").exists():
        raise ConfirmRefused(f"shortlist {sl['hash']} was already confirmed on validation ({d / 'result.json'}); "
                             "each frozen shortlist is confirmed once")
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "shortlist.json", {**sl, "frozen_utc": utc_now()})   # frozen before anything is computed
    md = md or load_dev_data(cfg, paths)
    check_panel_fields(md)
    log(f"shortlist {sl['hash']} frozen ({len(sl['items'])} formulas); computing validation once ...")
    ctx = build_context(md, cfg, "validation")
    month_end = pd.Series(list(ctx.ts[1:]) + [ctx.t_end])
    halves = cfg.evaluation.subperiods.validation
    items, frames = [], []
    for it in sl["items"]:
        sc = score_candidate(ctx, parse(it["expr"]), _seed(cfg, it["hash"]))
        ser = sc["series"].reset_index(drop=True)
        ic_h, qq_h = _half_stats(ser, month_end, halves)
        checks = [(sc["ic"]["mean"] > 0, "validation: mean IC > 0"),
                  (sc["q5_q1"]["mean"] > 0, "validation: mean Q5-Q1 > 0"),
                  (all(np.isfinite(ic_h)) and all(h > 0 for h in ic_h), "mean IC > 0 in both validation halves"),
                  (all(np.isfinite(qq_h)) and all(h > 0 for h in qq_h), "mean Q5-Q1 > 0 in both validation halves")]
        ok = all(c for c, _ in checks)
        items.append({**it, "ic_mean": sc["ic"]["mean"], "ic_t": sc["ic"]["nw_t"], "q5q1_mean": sc["q5_q1"]["mean"],
                      "q5q1_t": sc["q5_q1"]["nw_t"], "ic_halves": ic_h, "q5q1_halves": qq_h,
                      "active_sharpe_m": sc["active"]["sharpe_m"], "active_gross_sharpe_m": sc["active"]["gross_sharpe_m"],
                      "n_months": sc["active"]["n"], "coverage": sc["coverage"], "turnover": sc["turnover"],
                      "causality": sc["causality"], "confirmed": bool(ok), "reasons": [w for c, w in checks if not c]})
        s = ser[["date", "n", "coverage", "ic", "q5_q1", "active", "active_gross"]].copy()
        s.insert(0, "hash", it["hash"])
        frames.append(s)
    commit, _ = git_info(paths.repo)
    chash = config_hash(cfg)
    rows = []
    for k, it in enumerate(items):
        rows.append({"run_id": f"confirm_{sl['hash']}_{k:02d}", "created_utc": utc_now(), "git_commit": commit,
                     "config_hash": chash, "snapshot_id": snap, "period": "validation", "actor": "human",
                     "experiment_type": CONFIRM,
                     "params_json": json.dumps({"expr": it["expr"], "hash": it["hash"], "shortlist": sl["hash"]},
                                               sort_keys=True),
                     "parent_run_id": "", "method": METHOD, "cost_bps": cfg.costs_bps.base, "haircut": "base",
                     "net_sharpe_m": it["active_sharpe_m"], "gross_sharpe_m": it["active_gross_sharpe_m"],
                     "n_months": it["n_months"], "status": "valid",
                     "notes": "CONFIRMED" if it["confirmed"] else "NOT CONFIRMED: " + "; ".join(it["reasons"])})
    append_rows(paths.ledger, rows)
    pd.concat(frames, ignore_index=True).to_csv(d / "series.csv", index=False, lineterminator="\n")
    result = {"hash": sl["hash"], "snapshot_id": snap, "data_hash": sl["data_hash"],
              "created_utc": utc_now(), "period": "validation",
              "halves": [[str(a), str(b)] for a, b in halves], "items": items}
    write_json(d / "result.json", clean(result))
    return {**result, "dir": d}


def load_confirmations(paths) -> list[dict]:
    out = []
    for p in sorted(confirm_dir(paths).glob("*/result.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out
