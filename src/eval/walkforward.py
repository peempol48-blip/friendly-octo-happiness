"""E6.1 walk-forward choice of weighting method (prereg Addendum E6.1).

At the end of each year the method with the best net Sharpe so far is picked and held for the next year.
A holding month is labelled by the month-end at which its return is known, so the decision made on the last
trading day of December Y (held over January Y+1) belongs to test year Y+1 and is never used for selection.
Inputs are the monthly net excess returns (base cost, base haircut) that the train and validation backtests
of one config hash already wrote; no new backtest is run. One ledger row per run pair
(experiment_type=walkforward_methods, period=walkforward), which never enters a train or validation N.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.robust import mean_test, sharpe

CANDIDATES = ("static", "market_only", "factor_only", "both")
EXPERIMENT = "walkforward_methods"
PERIOD = "walkforward"
SEED_OFFSET = 601


def folds(months: pd.DatetimeIndex, min_selection_years: int) -> list[tuple[int, pd.DatetimeIndex, pd.DatetimeIndex]]:
    """(test year, selection months, test months): selection = every month dated in an earlier year."""
    months = pd.DatetimeIndex(months).sort_values()
    years = sorted(set(months.year))
    out = []
    for y in years:
        if sum(1 for x in years if x < y) < min_selection_years:
            continue
        out.append((int(y), months[months.year < y], months[months.year == y]))
    return out


def _choose(table: pd.DataFrame, sel: pd.DatetimeIndex, candidates) -> str:
    best, best_sr = candidates[0], sharpe(table.loc[sel, candidates[0]].to_numpy())
    for c in candidates[1:]:
        sr = sharpe(table.loc[sel, c].to_numpy())
        if np.isfinite(sr) and (not np.isfinite(best_sr) or sr > best_sr):     # ties keep the earlier candidate
            best, best_sr = c, sr
    return best


def _one(table: pd.DataFrame, cfg, min_years: int, candidates) -> dict:
    fs = folds(table.index, min_years)
    chosen, parts = {}, []
    for y, sel, test in fs:
        c = _choose(table, sel, candidates)
        chosen[str(y)] = c
        parts.append(table.loc[test, c] - table.loc[test, "static"])
    if not parts:
        return {"test_years": [], "chosen": {}, "mean_diff": None, "p_one_sided": None, "ci90": [None, None],
                "n_months": 0, "halves": [], "sharpe_diff_m": None}
    diff = pd.concat(parts)
    b = cfg.evaluation.bootstrap
    mt = mean_test(diff.to_numpy(), block=b.block_months, n_boot=b.n, seed=cfg.seed + SEED_OFFSET)
    years = [y for y, _, _ in fs]
    first = set(years[: math.ceil(len(years) / 2)])
    in_first = np.array([d.year in first for d in diff.index])
    halves = [float(diff[in_first].mean()), float(diff[~in_first].mean())] if (~in_first).any() else \
        [float(diff[in_first].mean())]
    sr = sharpe(diff.to_numpy())
    return {"test_years": [str(y) for y in years], "chosen": chosen, "mean_diff": float(diff.mean()),
            "p_one_sided": mt["p_one_sided"], "ci90": mt["ci90"], "n_months": int(len(diff)), "halves": halves,
            "sharpe_diff_m": float(sr) if np.isfinite(sr) else None}


def walk_forward_table(table: pd.DataFrame, cfg, min_selection_years: int | None = None) -> dict:
    """Walk-forward on a (month x method) table of monthly net excess returns."""
    from src.gates import wf_gate

    k = cfg.research.wf_min_selection_years if min_selection_years is None else int(min_selection_years)
    table = table.sort_index()
    res = _one(table, cfg, k, [c for c in CANDIDATES if c in table.columns])
    res["single"] = {m: {x: v for x, v in _one(table, cfg, k, ["static", m]).items()
                         if x in ("chosen", "mean_diff", "p_one_sided", "halves", "n_months")}
                     for m in ("market_only", "factor_only") if m in table.columns}
    res["gate"] = wf_gate(cfg, res)
    return res


def load_table(cfg, tr: dict, va: dict) -> pd.DataFrame:
    from src.config import config_hash
    from src.manifest import sha256_file

    frames = []
    if not tr.get("data_hash") or tr["data_hash"] != va.get("data_hash"):
        raise ValueError("Missing or mismatched walk-forward data")
    for period, run in (("train", tr), ("validation", va)):
        root = Path(run["dir"])
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf8"))
        path = root / "monthly_returns.parquet"
        if (run["period"] != period or run["experiment"] != "baseline" or not run["g0"]
                or manifest["run_id"] != run["run_id"] or run["run_id"] != root.name
                or manifest["config_hash"] != config_hash(cfg) or run["config_hash"] != config_hash(cfg)
                or manifest["data_hash"] != run["data_hash"] or manifest["snapshot_id"] != cfg.data.snapshot_id
                or manifest["outputs"].get(path.name) != sha256_file(path)
                or manifest["outputs"].get("metrics.json") != sha256_file(root / "metrics.json")):
            raise ValueError(f"Unverified walk-forward input: {period}")
        mr = pd.read_parquet(path)
        mr = mr[(mr["cost_bps"] == float(cfg.costs_bps.base)) & (mr["haircut"] == "base")
                & mr["method"].isin(CANDIDATES)]
        frame = mr.pivot(index="date", columns="method", values="excess").sort_index()
        lo, hi = cfg.period_bounds(period)
        expected = pd.period_range(lo, hi, freq="M")
        if period == "train" and not frame.empty and frame.index[0].to_period("M") == expected[0] + 1:
            # The initial universe has no December decision for January.
            expected = expected[1:]
        if (set(frame) != set(CANDIDATES) or not np.isfinite(frame.to_numpy()).all()
                or not frame.index.to_period("M").equals(expected) or frame.index.max() >= cfg.holdout_start):
            raise ValueError(f"Incomplete walk-forward months or methods: {period}")
        frames.append(frame)
    t = pd.concat(frames).sort_index()
    t.index = pd.DatetimeIndex(t.index)
    if t.index.has_duplicates:
        raise ValueError("train and validation runs overlap in months")
    return t[[c for c in CANDIDATES if c in t.columns]]


def wf_dir(paths, tr: dict, va: dict) -> Path:
    return paths.runs / "walkforward" / f"{tr['run_id']}__{va['run_id']}"


def verified_result(cfg, paths, tr, va):
    """Verify a saved choice against the inputs and the single matching ledger row; never write."""
    from src.config import config_hash
    from src.eval.metrics import clean
    from src.ledger import read_ledger
    from src.manifest import sha256_file
    from src.runs import is_stale

    if is_stale(paths, tr) or is_stale(paths, va):
        raise ValueError("Stale walk-forward baseline")
    root = wf_dir(paths, tr, va)
    path = root / "result.json"
    saved = json.loads(path.read_text(encoding="utf8"))
    manifest_path = root / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        if (manifest["outputs"].get("result.json") != sha256_file(path)
                or manifest["config_hash"] != config_hash(cfg)):
            raise ValueError("Walk-forward manifest mismatch")
    expected = clean(walk_forward_table(load_table(cfg, tr, va), cfg))
    if (any(saved.get(k) != v for k, v in expected.items())
            or saved["train_run_id"] != tr["run_id"] or saved["validation_run_id"] != va["run_id"]
            or saved["candidates"] != list(CANDIDATES)):
        raise ValueError("Walk-forward result does not reproduce")
    ledger = read_ledger(paths.ledger)
    hits = ledger[ledger.run_id == f"wf_{tr['run_id']}__{va['run_id']}"]
    if len(hits) != 1:
        raise ValueError("Walk-forward ledger mismatch")
    row = hits.iloc[0]
    score = expected["sharpe_diff_m"]
    if (row.status != "valid" or row.experiment_type != EXPERIMENT or row.period != PERIOD
            or row.config_hash != config_hash(cfg) or row.parent_run_id != va["run_id"]
            or row.n_months != expected["n_months"]
            or (score is None and pd.notna(row.net_sharpe_m))
            or (score is not None and not np.isclose(float(row.net_sharpe_m), score, rtol=0, atol=1e-12))):
        raise ValueError("Walk-forward ledger content mismatch")
    return saved


def walk_forward(cfg, paths, tr: dict, va: dict) -> dict:
    """Run once per (train, validation) pair; a second call returns the stored result and writes nothing."""
    from src.config import config_hash
    from src.eval.metrics import clean
    from src.ledger import append_rows, read_ledger
    from src.manifest import git_info, utc_now, write_json
    from src.runs import is_stale

    if is_stale(paths, tr) or is_stale(paths, va):
        raise ValueError("Stale walk-forward baseline")
    d = wf_dir(paths, tr, va)
    p = d / "result.json"
    if p.exists():
        return {**verified_result(cfg, paths, tr, va), "dir": d, "reused": True}
    if (read_ledger(paths.ledger).run_id == f"wf_{tr['run_id']}__{va['run_id']}").any():
        raise ValueError("Missing existing walk-forward result. Restore it before continuing.")
    res = walk_forward_table(load_table(cfg, tr, va), cfg)
    res = clean({**res, "train_run_id": tr["run_id"], "validation_run_id": va["run_id"],
                 "created_utc": utc_now(), "candidates": list(CANDIDATES),
                 "statistic": "monthly net excess return of the walk-forward choice minus static"})
    d.mkdir(parents=True, exist_ok=True)
    write_json(p, res)
    commit, _ = git_info(paths.repo)
    append_rows(paths.ledger, [{
        "run_id": f"wf_{tr['run_id']}__{va['run_id']}", "created_utc": res["created_utc"], "git_commit": commit,
        "config_hash": config_hash(cfg), "snapshot_id": cfg.data.snapshot_id, "period": PERIOD, "actor": "system",
        "experiment_type": EXPERIMENT,
        "params_json": json.dumps({"train_run_id": tr["run_id"], "validation_run_id": va["run_id"]}, sort_keys=True),
        "parent_run_id": va["run_id"], "method": "walkforward_choice", "cost_bps": cfg.costs_bps.base,
        "haircut": "base", "net_sharpe_m": res["sharpe_diff_m"], "n_months": res["n_months"], "g0_pass": True,
        "status": "valid", "notes": "WF PASS" if res["gate"]["pass"] else "WF FAIL: " + "; ".join(res["gate"]["reasons"]),
    }])
    return {**res, "dir": d, "reused": False}
