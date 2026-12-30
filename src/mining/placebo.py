"""E6.2 placebo controls for mined formulas (prereg Addendum E6.2).

Permutation placebo (gate G5p): keep a formula's values at each date T, shuffle them across the members
priced at T (independently per T), and recompute the Newey-West t of the mean rank IC. The formula passes
G5p when its own IC t is above the 95th percentile of the placebo t values. It answers "is this better than
noise of the same shape?".

Random-formula placebo (reported, never gated): formulas drawn at random from the formula language, scored
exactly like mined ones. The pass rate is what blind search achieves.

Placebo evaluations are ledgered as experiment_type=mined_placebo. They can never be selected, so they do not
enter G5's N, and they carry no Sharpe (a control is not a strategy), so they add nothing to any V.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.robust import dsr_for_series, nw_t
from src.mining.dsl import DSLError, ast_hash, parse, validate

EXPERIMENT = "mined_placebo"
RANDOM_SEED_OFFSET = 701
QUANTILE = 0.95
WINDOWS = (5, 10, 21, 63, 126, 252)
PRICES = ("adj_close", "adj_open", "adj_high", "adj_low")


def placebo_dir(paths, snapshot_id) -> Path:
    return paths.runs / "mining_placebo" / str(snapshot_id)


def placebo_path(paths, snapshot_id, name: str) -> Path:
    """Where the result `name` for the data now on disk is, or goes. A result computed on other data keeps its
    file; the new one goes to a subfolder named after the current data."""
    from src.mining.store import on_current_data
    from src.runs import data_fingerprint

    p = placebo_dir(paths, snapshot_id) / name
    if p.exists() and not on_current_data(paths, json.loads(p.read_text(encoding="utf-8"))):
        return p.parent / str(data_fingerprint(paths))[:12] / name
    return p


# ----------------------------------------------------------------------------- permutation placebo
def _rank_pairs(ctx, values: dict) -> list:
    """Per month: (ranks of the formula values, centred ranks of the forward returns) over the names that
    have both, or None for a month the scoring path would skip. Same rule as score_candidate."""
    min_n = ctx.cfg.universe.min_eligible
    out = []
    for t in ctx.ts:
        v = values[t]
        if len(v) < min_n or v.nunique() < 2:
            out.append(None)
            continue
        df = pd.concat([v.rename("s"), ctx.fwd[t].rename("r")], axis=1).dropna()
        if len(df) < 3:
            out.append(None)
            continue
        rs = df["s"].rank().to_numpy(float)
        rr = df["r"].rank().to_numpy(float)
        rr = rr - rr.mean()
        out.append((rs, rr, float(np.sqrt((rr**2).sum()))))
    return out


def _ics(pairs: list, rng=None) -> np.ndarray:
    ics = np.full(len(pairs), np.nan)
    for k, p in enumerate(pairs):
        if p is None:
            continue
        rs, rr, rr_norm = p
        if rng is not None:
            rs = rng.permutation(rs)
        a = rs - rs.mean()
        den = float(np.sqrt((a**2).sum())) * rr_norm
        ics[k] = float((a * rr).sum() / den) if den > 0 else np.nan
    return ics


def ic_t(ctx, values: dict) -> float:
    """Newey-West t of the mean monthly rank IC, the statistic G5 uses."""
    return nw_t(_ics(_rank_pairs(ctx, values)), ctx.cfg.evaluation.nw_lag)


def permutation_placebo(ctx, values: dict, n: int, seed: int) -> dict:
    lag = ctx.cfg.evaluation.nw_lag
    pairs = _rank_pairs(ctx, values)
    t_obs = nw_t(_ics(pairs), lag)
    rng = np.random.default_rng(seed)
    ts = np.array([nw_t(_ics(pairs, rng), lag) for _ in range(int(n))], dtype=float)
    ts = ts[np.isfinite(ts)]
    p95 = float(np.quantile(ts, QUANTILE)) if len(ts) else float("nan")
    return {"t_obs": float(t_obs), "t_p95": p95, "n": int(len(ts)),
            "pass": bool(np.isfinite(t_obs) and np.isfinite(p95) and t_obs > p95)}


def _ledger_row(cfg, paths, run_id: str, method: str, params: dict, notes: str) -> dict:
    from src.config import config_hash
    from src.manifest import git_info, utc_now

    commit, _ = git_info(paths.repo)
    return {"run_id": run_id, "created_utc": utc_now(), "git_commit": commit, "config_hash": config_hash(cfg),
            "snapshot_id": cfg.data.snapshot_id, "period": "train", "actor": "system", "experiment_type": EXPERIMENT,
            "params_json": json.dumps(params, sort_keys=True), "parent_run_id": "", "method": method,
            "cost_bps": cfg.costs_bps.base, "haircut": "base", "status": "valid", "notes": notes[:500]}


def g5p_pass(paths, snapshot_id, h: str) -> bool | None:
    p = placebo_path(paths, snapshot_id, f"perm_{h}.json")
    if not p.exists():
        return None
    return bool(json.loads(p.read_text(encoding="utf-8"))["pass"])


def g5p_for_passers(cfg, paths, ctx, log=print) -> list[dict]:
    """G5p for every current G5 passer of this snapshot; computed and ledgered once per formula."""
    from src.ledger import append_rows
    from src.manifest import utc_now, write_json
    from src.mining.pipeline import _seed
    from src.mining.score import factor_values
    from src.mining.store import passed
    from src.runs import data_fingerprint

    snap = cfg.data.snapshot_id
    out = []
    for r in passed(paths, snap, cfg.mining).itertuples():
        p = placebo_path(paths, snap, f"perm_{r.hash}.json")
        if p.exists():
            out.append({**json.loads(p.read_text(encoding="utf-8")), "reused": True})
            continue
        res = permutation_placebo(ctx, factor_values(ctx, parse(r.expr)), cfg.research.placebo_permutations,
                                  _seed(cfg, r.hash))
        rec = {"hash": r.hash, "expr": r.expr, **res, "quantile": QUANTILE, "created_utc": utc_now(),
               "data_hash": data_fingerprint(paths)}
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json(p, rec)
        verdict = "G5p PASS" if res["pass"] else "G5p FAIL"
        append_rows(paths.ledger, [_ledger_row(
            cfg, paths, f"placebo_perm_{r.hash}", "permutation_placebo", {"expr": r.expr, "hash": r.hash},
            f"{verdict}: IC t {res['t_obs']:.3f} vs 95th percentile {res['t_p95']:.3f} of {res['n']} permutations")])
        log(f"  {r.expr}  ->  {verdict} (IC t {res['t_obs']:.2f}, placebo 95th percentile {res['t_p95']:.2f})")
        out.append({**rec, "reused": False})
    return out


# ----------------------------------------------------------------------------- random formulas
def _level(rng, kind: str, depth: int) -> str:
    base = str(rng.choice(PRICES)) if kind == "p" else "volume"
    if depth <= 0 or rng.random() < 0.5:
        return base
    op = str(rng.choice(["ts_mean", "ts_min", "ts_max", "delay"]))
    return f"{op}({_level(rng, kind, depth - 1)}, {int(rng.choice(WINDOWS))})"


def _unitless(rng, depth: int) -> str:
    w = int(rng.choice(WINDOWS))
    if depth <= 0:
        kind = str(rng.choice(["ret", "p", "v"]))
        return "ret" if kind == "ret" else f"{_level(rng, kind, 1)} / {_level(rng, kind, 1)}"
    k = int(rng.integers(0, 10))
    if k == 0:
        kind = str(rng.choice(["p", "v"]))
        return f"{_level(rng, kind, 1)} / {_level(rng, kind, 1)}"
    if k == 1:
        return f"{rng.choice(['ts_mean', 'ts_std', 'ts_sum', 'ts_min', 'ts_max'])}({_unitless(rng, depth - 1)}, {w})"
    if k == 2:
        return f"ts_rank({_level(rng, str(rng.choice(['p', 'v'])), 1)}, {w})"
    if k == 3:
        return f"ts_zscore({_level(rng, str(rng.choice(['p', 'v'])), 1)}, {w})"
    if k == 4:
        a = _level(rng, str(rng.choice(["p", "v"])), 0) if rng.random() < 0.5 else "ret"
        b = _level(rng, str(rng.choice(["p", "v"])), 0) if rng.random() < 0.5 else "ret"
        return f"ts_corr({a}, {b}, {max(w, 10)})"
    if k == 5:
        return f"-({_unitless(rng, depth - 1)})"
    if k == 6:
        return f"({_unitless(rng, depth - 1)}) {rng.choice(['-', '+', '*'])} ({_unitless(rng, depth - 1)})"
    if k == 7:
        return f"rank({_unitless(rng, depth - 1)})"
    if k == 8:
        return f"delta({_unitless(rng, depth - 1)}, {w})"
    return f"sign(delta({_level(rng, 'p', 0)}, {w}))"


def random_formulas(cfg, n: int, seed: int) -> list[str]:
    """n distinct formulas drawn from the formula language; unitless by construction and valid under the
    same limits as mined formulas. Deterministic for a seed."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    for _ in range(200 * max(int(n), 1)):
        if len(out) >= n:
            break
        expr = _unitless(rng, int(rng.integers(1, 4)))
        try:
            node = parse(expr)
            validate(node, cfg.mining)
        except DSLError:
            continue
        h = ast_hash(node)
        if h in seen or expr == "ret":
            continue
        seen.add(h)
        out.append(expr)
    if len(out) < n:
        raise RuntimeError(f"could not draw {n} valid random formulas (got {len(out)})")
    return out


def random_placebo(cfg, paths, ctx, log=print) -> dict:
    """Score cfg.research.random_formulas random formulas on train exactly like mined ones; once per snapshot."""
    from src.eval.metrics import clean
    from src.gates import g5_gate
    from src.ledger import append_rows
    from src.manifest import utc_now, write_json
    from src.mining.pipeline import _seed
    from src.mining.score import score_candidate
    from src.runs import data_fingerprint

    snap = cfg.data.snapshot_id
    p = placebo_path(paths, snap, "random.json")
    if p.exists():
        return {**json.loads(p.read_text(encoding="utf-8")), "reused": True}
    seed = int(cfg.seed) + RANDOM_SEED_OFFSET
    exprs = random_formulas(cfg, cfg.research.random_formulas, seed)
    scored = []
    for e in exprs:
        node = parse(e)
        h = ast_hash(node)
        scored.append((e, h, score_candidate(ctx, node, _seed(cfg, h))))
    srs = [sc["active"]["sharpe_m"] for _, _, sc in scored if np.isfinite(sc["active"]["sharpe_m"])]
    var = float(np.var(srs, ddof=1)) if len(srs) >= 2 else float("nan")
    rows, ledger = [], []
    for k, (e, h, sc) in enumerate(scored):
        dsr = dsr_for_series(sc["series"]["active"].values, len(scored), var)["dsr"]
        g = g5_gate(cfg, sc, dsr)
        rows.append({"expr": e, "hash": h, "ic_mean": sc["ic"]["mean"], "ic_t": sc["ic"]["nw_t"],
                     "q5q1_t": sc["q5_q1"]["nw_t"], "active_sharpe_m": sc["active"]["sharpe_m"], "dsr": dsr,
                     "coverage": sc["coverage"], "g5_pass": bool(g["pass"]), "g5_reasons": "; ".join(g["reasons"])})
        ledger.append(_ledger_row(cfg, paths, f"placebo_random_{snap}_{k:03d}", "random_formula",
                                  {"expr": e, "hash": h},
                                  "random formula: " + ("G5 PASS" if g["pass"] else "G5 FAIL")))
        log(f"  [random] {e}  ->  " + ("G5 PASS" if g["pass"] else "G5 FAIL"))
    n_pass = int(sum(r["g5_pass"] for r in rows))
    res = clean({"snapshot_id": snap, "data_hash": data_fingerprint(paths), "seed": seed, "n": len(rows), "n_g5_pass": n_pass,
                 "pass_rate": n_pass / len(rows) if rows else None, "rows": rows, "created_utc": utc_now(),
                 "note": "reported, never gated: the G5 pass rate of blind search over the formula language"})
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, res)
    append_rows(paths.ledger, ledger)
    return {**res, "reused": False}
