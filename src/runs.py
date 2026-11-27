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
