"""Finding runs on disk (read-only helpers shared by the CLI, gates, agent and app)."""

from __future__ import annotations

import json
from pathlib import Path


class RunLookupError(Exception):
    pass


def load_metrics(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8"))


def list_runs(paths) -> list[dict]:
    """All runs with a metrics.json, oldest first. Each item: run_id, dir, period, experiment, g0, config_hash."""
    out = []
    if not paths.runs.exists():
        return out
    for d in sorted(p for p in paths.runs.iterdir() if p.is_dir() and (p / "metrics.json").exists()):
        m = load_metrics(d)
        out.append({"run_id": m["run_id"], "dir": d, "period": m["period"],
                    "experiment": m["experiment"]["type"], "g0": bool(m["g0"]["pass"]),
                    "config_hash": m["config_hash"], "parent_run_id": m.get("parent_run_id")})
    return out


def latest_valid(paths, period: str, config_hash: str | None = None, experiment: str = "baseline") -> dict | None:
    cands = [r for r in list_runs(paths) if r["period"] == period and r["g0"] and r["experiment"] == experiment
             and (config_hash is None or r["config_hash"] == config_hash)]
    return cands[-1] if cands else None


def latest_pair(paths, run_id: str | None = None) -> tuple[dict, dict]:
    """(train run, validation run) for gates: the given run plus the latest valid baseline run of the
    other period with the same config hash; or, with no run id, the latest valid validation run."""
    runs = list_runs(paths)
    if run_id:
        hit = [r for r in runs if r["run_id"] == run_id]
        if not hit:
            raise RunLookupError(f"run {run_id} not found under {paths.runs}")
        base = hit[0]
    else:
        # the newest validation run that has a valid train run with the same config (a newer validation run
        # made under a changed config is skipped until its train run exists)
        vals = [r for r in runs if r["period"] == "validation" and r["g0"] and r["experiment"] == "baseline"]
        if not vals:
            raise RunLookupError(f"no valid validation run under {paths.runs}; run `backtest --period validation`")
        complete = [v for v in vals if latest_valid(paths, "train", v["config_hash"]) is not None]
        base = complete[-1] if complete else vals[-1]
    if base["period"] not in ("train", "validation"):
        raise RunLookupError("gates compare a train run with a validation run")
    other = "train" if base["period"] == "validation" else "validation"
    pair = latest_valid(paths, other, base["config_hash"])
    if pair is None:
        raise RunLookupError(f"no valid {other} run with config {base['config_hash'][:8]}; "
                             f"run `backtest --period {other}`")
    return (pair, base) if other == "train" else (base, pair)


def reusable_pair(paths, cfg):
    """Latest valid baseline pair made with this config hash and snapshot, or None (prereg Addendum E7.4:
    `open --mode baseline` re-uses it instead of adding trials)."""
    from src.config import config_hash

    h = config_hash(cfg)
    tr, va = latest_valid(paths, "train", h), latest_valid(paths, "validation", h)
    if tr is None or va is None:
        return None
    if any(load_metrics(x["dir"]).get("snapshot_id") != cfg.data.snapshot_id for x in (tr, va)):
        return None
    return tr, va


def write_gates_report(cfg, paths, tr: dict, va: dict, created_utc: str | None = None) -> tuple[Path, dict]:
    """Evaluate G0-G4 for a (train, validation) pair, write <validation run>/gates.json and the post hoc
    diagnostics next to it. Returns (gates.json path, report)."""
    from src.eval.diagnostics import posthoc
    from src.gates import evaluate_gates, g4_gate
    from src.manifest import utc_now, write_json

    mt, mv = load_metrics(tr["dir"]), load_metrics(va["dir"])
    report = evaluate_gates(cfg, mt, mv)
    agents = [x for x in list_runs(paths) if x["experiment"] != "baseline" and x["parent_run_id"] == va["run_id"]]
    if agents:
        adir = agents[-1]["dir"]
        if (adir / "g4.json").exists():
            report["G4"] = json.loads((adir / "g4.json").read_text(encoding="utf-8"))
        else:
            review_p = adir / "review.json"
            review = json.loads(review_p.read_text(encoding="utf-8")) if review_p.exists() else None
            report["G4"] = g4_gate(cfg, load_metrics(adir), review)
        report["G4"]["run_id"] = agents[-1]["run_id"]
    report["created_utc"] = created_utc or utc_now()
    out = Path(va["dir"]) / "gates.json"
    write_json(out, report)
    posthoc(cfg, paths, tr, va)
    return out, report
