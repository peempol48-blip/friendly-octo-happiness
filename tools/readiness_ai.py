"""Local novelty detection and evidence checks. No API, external model or trading authority."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.checkpoints import CheckpointError, load_checks, require_prereg_sections, require_real_data_ready
from src.data.survivorship import exit_table
from src.eval.walkforward import folds, load_table, verified_result, wf_dir
from src.ledger import read_ledger
from src.manifest import sha256_file

FEATURES = ("coverage_change", "mom_change", "lv_change", "mom_missing", "lv_missing")
LABELS = ("สัดส่วนหุ้นที่มีราคา", "จำนวนหุ้น Momentum", "จำนวนหุ้น Low Vol",
          "ราคาขาด Momentum", "ราคาขาด Low Vol")


def detect(features, warmup=36, k=5):
    """Novelty relative to earlier months only. Refit scales and leave-one-out cutoff each month."""
    x = features.loc[:, list(FEATURES)].to_numpy(dtype=float)
    if (len(x) <= warmup or warmup <= k or k < 1 or not np.isfinite(x).all()
            or not features.index.is_monotonic_increasing or features.index.has_duplicates):
        raise ValueError("Invalid anomaly model history")
    out = []
    for i in range(warmup, len(x)):
        prior = x[:i]
        scale = np.maximum(prior.std(axis=0), [0.002, 1, 1, 1, 1])
        hist = prior / scale
        distances = cdist(hist, hist)
        np.fill_diagonal(distances, np.inf)
        reference = np.partition(distances, k - 1, axis=1)[:, :k].mean(axis=1)
        cutoff = float(np.quantile(reference, 0.99))
        delta = (x[i] - prior) / scale
        distances = np.linalg.norm(delta, axis=1)
        neighbours = np.argsort(distances, kind="stable")[:k]
        score = float(distances[neighbours].mean())
        driver = int(np.square(delta[neighbours]).mean(axis=0).argmax())
        out.append(dict(month=str(features.index[i].date()), history=i, score=score, cutoff=cutoff,
                        flag=score > cutoff, driver=LABELS[driver], value=float(x[i, driver]),
                        feature=FEATURES[driver]))
    return pd.DataFrame(out)


def inspect_data(frame, monthly):
    if not frame.holding.equals(monthly.holding):
        raise ValueError("AI input months differ")
    f = monthly.set_index("holding")[["mom_missing", "lv_missing"]].copy()
    f["coverage_change"] = frame.set_index("holding").coverage.diff()
    for name in ("mom", "lv"):
        f[name + "_change"] = monthly.set_index("holding")[name + "_n"].diff()
    return detect(f.iloc[1:])


def approval(paths):
    try:
        require_real_data_ready(paths.repo)
        require_prereg_sections(paths.repo, ("Addendum E6",))
    except CheckpointError:
        return False
    return True


def official(paths, cfg, pair):
    """Never create or approve a trial. Verify E6 only when authorized and already recorded."""
    tr, va = pair
    path = wf_dir(paths, tr, va) / "result.json"
    if not approval(paths):
        if path.exists():
            raise ValueError("Stored E6 result exists but cannot verify approval. Check Git and checkpoints.")
        return {"state": "locked"}
    if not path.exists():
        if read_ledger(paths.ledger).run_id.eq(f"wf_{tr['run_id']}__{va['run_id']}").any():
            raise ValueError("E6 result missing for an existing ledger row")
        return {"state": "pending"}
    result = verified_result(cfg, paths, tr, va)
    table = load_table(cfg, tr, va)
    records = []
    for year, prior, test in folds(table.index, cfg.research.wf_min_selection_years):
        chosen = result["chosen"][str(year)]
        if len(test) != 12 or prior.max() >= test.min() or test.max() >= cfg.holdout_start:
            raise ValueError("E6 calendar mismatch")
        records.append(dict(year=year, months=len(prior), start=str(prior.min().date()),
                            end=str(prior.max().date()), method=chosen,
                            diff=float((table.loc[test, chosen] - table.loc[test, "static"]).mean())))
    if [x["year"] for x in records] != list(range(2006, 2019)) or result["n_months"] != 156:
        raise ValueError("Expected E6 years 2006 through 2018")
    return dict(state="checked", passed=result["gate"]["pass"], p=result["p_one_sided"],
                mean=result["mean_diff"], halves=result["halves"], rows=records,
                p_limit=cfg.gates.p_timing, digest=sha256_file(path))


def signatures(paths, tr, va):
    files = [paths.processed / n for n in ("panel_dev.parquet", "universe.parquet", "calendar.parquet",
                                           "price_status.parquet", "build_manifest.json", "run_manifest.json")]
    for run in (tr, va):
        files.extend(run / name for name in ("run_manifest.json", "metrics.json", "monthly_returns.parquet",
                                             "portfolio_nav.parquet", "targets.parquet", "fills.parquet",
                                             "market_state.parquet", "scores.parquet", "ic_series.parquet"))
    files.extend(va / name for name in ("gates.json", "gates_run_manifest.json"))
    files.extend(paths.repo / name for name in ("app.py", "tools/readiness_ai.py", "tools/portfolio_folds.py",
                                                "tools/lab_check.py", "src/app_readiness.py", "src/engine.py",
                                                "src/eval/walkforward.py", "src/execution.py", "src/signals.py",
                                                "src/weights.py", "src/states.py", "src/gates.py"))
    return [sha256_file(p) for p in files]


def audit(paths, cfg, md, frame, monthly, pair, summary):
    model = inspect_data(frame, monthly)
    events = exit_table(md.universe, cfg.dev_end)
    seen = int(events.priced_at_exit.sum())
    enough = bool(len(events) and seen / len(events) >= cfg.research.exit_coverage_min)
    flags = int(model.flag.sum())
    wf = official(paths, cfg, pair)
    checks = load_checks(paths.human_checks)
    tr, va = (summary["periods"][p] for p in ("train", "validation"))
    gate = summary["gates"]
    conditions = {
        "coverage": not tr["g5_coverage_blocked"],
        "exits": enough,
        "regimes": not (tr["g3a_sample_blocked"] or va["g3a_sample_blocked"]),
        "G1": any(gate["G1"].values()),
        "G3a": gate["G3a"],
        "G3b": any(gate["G3b"].values()),
        "E6": wf.get("passed") is True,
    }
    missing = [k for k, ok in conditions.items() if not ok]
    issues = []
    if flags:
        issues.append("anomalies")
    if summary["volume"]["zero_fills"] or summary["volume"]["missing"]:
        issues.append("volume")
    if not checks["hand_trace_verified"]:
        issues.append("hand_trace")
    verdict = "blocked" if missing else "review" if issues else "checks_passed"
    return dict(verdict=verdict, blockers=missing, review=issues, checks=conditions, e6=wf,
                exits=len(events), priced=seen, exit_min=cfg.research.exit_coverage_min,
                algorithm="kNN", neighbors=5, percentile=99, warmup=36,
                scored=len(model), flagged=flags, alerts=model[model.flag].to_dict("records"),
                inputs=signatures(paths, pair[0]["dir"], pair[1]["dir"]),
                human=checks, ledger=sha256_file(paths.ledger)), model


def verify_rollup(annual, detail):
    """Reconcile every monthly record against the annual CSV before the report can pass."""
    for r in annual.itertuples():
        rows = detail[(detail.year == r.year) & (detail.method == r.method)].sort_values("holding")
        if (len(rows) != 12 or rows.holding.dt.month.tolist() != list(range(1, 13))
                or not rows.holding.dt.year.eq(r.year).all() or rows.decision.iloc[0] != r.train_end
                or r.train_end >= r.test_start or not np.isfinite(rows[["net", "static"]]).all().all()
                or not np.isclose((1 + rows.net).prod() - 1, r.test_return, atol=1e-12, rtol=0)
                or not np.isclose((1 + rows.static).prod() - 1, r.static_return, atol=1e-12, rtol=0)
                or not rows.conditional.isna().equals(rows.train_n.lt(3))
                or rows.conditional.count() != r.matched):
            raise ValueError(f"Portfolio check failed: {r.year} {r.method}")


def load_verified(ctx, cfg):
    """Refuse old or modified reports on read, including changed permissions and late E6 results."""
    from src.app_folds import load_folds

    root = ctx.paths.reports / "lab_check"
    status, *_ = load_folds(ctx, cfg)
    review = status["ai"]
    digest = (root / "status.sha256").read_text(encoding="ascii").strip()
    path = wf_dir(ctx.paths, {"run_id": ctx.train["run_id"]}, {"run_id": ctx.validation["run_id"]}) / "result.json"
    if (sha256_file(root / "status.json") != digest or review["human"] != load_checks(ctx.paths.human_checks)
            or review["ledger"] != sha256_file(ctx.paths.ledger)
            or review["inputs"] != signatures(ctx.paths, ctx.train["_dir"], ctx.validation["_dir"])
            or approval(ctx.paths) != (review["e6"]["state"] != "locked")
            or any(sha256_file(root / f"{name}.csv") != status["hashes"][name]
                   for name in ("ai_months", "comparison", "execution", "monthly"))):
        raise ValueError("Stale AI report")
    if review["e6"]["state"] != "locked" and (sha256_file(path) if path.exists() else None) != review["e6"].get("digest"):
        raise ValueError("E6 changed")
    return status
