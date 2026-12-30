"""Finding runs on disk (read-only helpers shared by the CLI, gates, agent and app)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class RunLookupError(Exception):
    pass


def load_metrics(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8"))


def data_fingerprint(paths) -> str | None:
    """One hash of the built development data (panel, universe, price status, calendar), or None before a build.
    A confirmed override or ticker-map row changes it while config and snapshot stay the same."""
    p = paths.processed / "build_manifest.json"
    if not p.exists():
        return None
    det = json.loads(p.read_text(encoding="utf-8")).get("determinism")
    return hashlib.sha256(json.dumps(det, sort_keys=True).encode()).hexdigest() if det else None


def unbuilt_changes(paths) -> list[str]:
    """Files the human confirms (overrides.csv, ticker_map.csv) that changed since the last `build`."""
    from src.data.build_panel import input_hashes

    p = paths.processed / "build_manifest.json"
    if not p.exists():
        return []
    built = json.loads(p.read_text(encoding="utf-8")).get("inputs", {})
    return [n for n, h in input_hashes(paths).items() if built.get(n, "?") != h]


def is_stale(paths, run: dict) -> bool:
    """True when the run was made on other data than the panel on disk (runs from before this check too), or when a
    confirmed data fix still waits for `build`."""
    return run["data_hash"] != data_fingerprint(paths) or bool(unbuilt_changes(paths))


def _data_hash(run_dir: Path) -> str | None:
    p = run_dir / "run_manifest.json"
    return json.loads(p.read_text(encoding="utf-8")).get("data_hash") if p.exists() else None


def list_runs(paths) -> list[dict]:
    """All runs with a metrics.json, oldest first. Each item: run_id, dir, period, experiment, g0, config_hash,
    parent_run_id, data_hash (None for runs made before it was recorded)."""
    out = []
    if not paths.runs.exists():
        return out
    for d in sorted(p for p in paths.runs.iterdir() if p.is_dir() and (p / "metrics.json").exists()):
        m = load_metrics(d)
        out.append({"run_id": m["run_id"], "dir": d, "period": m["period"],
                    "experiment": m["experiment"]["type"], "g0": bool(m["g0"]["pass"]),
                    "config_hash": m["config_hash"], "parent_run_id": m.get("parent_run_id"),
                    "data_hash": _data_hash(d)})
    return out


def _partner(runs: list[dict], base: dict, period: str) -> dict | None:
    """Latest valid baseline run of `period` with the same config and made on the same data as `base`."""
    cands = [r for r in runs if r["period"] == period and r["g0"] and r["experiment"] == "baseline"
             and r["config_hash"] == base["config_hash"] and r["data_hash"] == base["data_hash"]]
    return cands[-1] if cands else None


def latest_pair(paths, run_id: str | None = None) -> tuple[dict, dict]:
    """(train run, validation run) for gates: the given run plus the latest valid baseline run of the
    other period with the same config hash and data; or, with no run id, the latest valid validation run."""
    runs = list_runs(paths)
    if run_id:
        hit = [r for r in runs if r["run_id"] == run_id]
        if not hit:
            raise RunLookupError(f"run {run_id} not found under {paths.runs}")
        base = hit[0]
    else:
        # the newest validation run that has a valid train run with the same config and data (a newer validation
        # run made under a changed config or on rebuilt data is skipped until its train run exists)
        vals = [r for r in runs if r["period"] == "validation" and r["g0"] and r["experiment"] == "baseline"]
        if not vals:
            raise RunLookupError(f"no valid validation run under {paths.runs}; run `backtest --period validation`")
        complete = [v for v in vals if _partner(runs, v, "train") is not None]
        base = complete[-1] if complete else vals[-1]
    if base["period"] not in ("train", "validation"):
        raise RunLookupError("gates compare a train run with a validation run")
    other = "train" if base["period"] == "validation" else "validation"
    pair = _partner(runs, base, other)
    if pair is None:
        raise RunLookupError(f"no valid {other} run with config {base['config_hash'][:8]} on the same data; "
                             f"run `backtest --period {other}`")
    return (pair, base) if other == "train" else (base, pair)


def reusable_pair(paths, cfg):
    """Latest valid baseline pair made with this config hash and snapshot on the data now on disk, or None (prereg Addendum E7.4:
    `open --mode baseline` re-uses it instead of adding trials)."""
    from src.config import config_hash

    if unbuilt_changes(paths):
        return None
    want = {"config_hash": config_hash(cfg), "data_hash": data_fingerprint(paths)}
    runs = list_runs(paths)
    tr, va = _partner(runs, want, "train"), _partner(runs, want, "validation")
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
