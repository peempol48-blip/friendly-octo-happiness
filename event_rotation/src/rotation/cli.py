"""Audited local CLI. A run becomes visible only after the manifest is complete."""

import hashlib
import importlib.metadata
import json
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
import yaml

from .clock import Clock
from .config import load_config
from .data import digest, ingest

app = typer.Typer(pretty_exceptions_enable=False, add_completion=False)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(i) for i in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save(path, obj):
    path.write_text(
        json.dumps(clean(obj), indent=2, ensure_ascii=False, allow_nan=False, default=str),
        encoding="utf8",
    )


def fingerprint(c):
    return hashlib.sha256(c.model_dump_json().encode()).hexdigest()


def source_version():
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path("uv.lock")]
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()


def verify_manifest(path, c):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    if manifest["config_hash"] != fingerprint(c) or manifest["code_hash"] != source_version():
        raise ValueError("Stale config or source")
    for name, value in manifest["artifacts"].items():
        if not (path / name).is_file() or digest(path / name) != value:
            raise ValueError("Stale artifact " + name)
    if c.inputs:
        for name, sha in manifest["raw_hashes"].items():
            if digest(c.inputs[name]) != sha:
                raise ValueError("Stale input " + name)
    return manifest


def report_text(c, gate, metrics, forecast, audit):
    lines = [
        "# Event Rotation V3",
        f"**{c.mode.upper()}** • {gate['alpha']}",
        "",
        "Simulated prices, events and relationships only. No empirical claim."
        if c.mode == "fixture"
        else "Historical research. Causal attribution and future profitability remain uncertain.",
        "",
        f"Evaluated {audit['event_clusters']} event clusters across the input. Primary comparison uses {gate['sessions']} holdout decision dates and {gate['blocks']} overlapping-event blocks.",
        "",
        "|Book at base cost|Total return|Max drawdown|Buy fills|Fees (USD)|",
        "|---|---:|---:|---:|---:|",
    ]
    for key, row in metrics.items():
        if key.endswith(f"@{c.policy.one_way_cost_bps:g}") and not key.startswith("Random"):
            lines.append(
                f"|{key}|{row['total']:.2%}|{row['drawdown']:.2%}|{row['fills']}|{row['fees']:.2f}|"
            )
    lines += ["", "## Selective forecasts"]
    for h, row in forecast.items():
        lines.append(
            f"- {h} sessions • {row['test']} decisions • {row.get('reason_counts', 'insufficient training')}"
        )
    lines += [
        "",
        "## Interpretation",
        f"Base fees {c.policy.one_way_cost_bps:g} bps per side. Cash earns zero. Sharpe uses 252 trading sessions. Daily NAV is marked at the open after orders.",
        "M2 and M6 use the same decision dates. Their difference includes the effect of selecting cash. M3–M6 regression errors isolate added features. Read validation.json for paired uncertainty, scores and stress results.",
        "Flow and pressure are unavailable unless separately sourced. OHLCV indicates relative rotation only. Daily reference prices include any pre-release movement within a session. Opportunity decay holds exit time fixed.",
        "Unseen families and thin evidence can lead to abstention. Incomplete outcomes remain flagged. Empirical prediction intervals can fail under regime shifts. CPCV, PBO, intraday execution and live orders are outside this run.",
    ]
    return "\n".join(lines)


def pipeline(c, clock, tables, audit, folder):
    import duckdb
    from threadpoolctl import threadpool_limits

    from .controls import stress_grid
    from .market import Market
    from .models import predict, without_family
    from .portfolio import evaluate
    from .replay import build_features, build_labels, clusters, rotation_evidence
    from .study import study
    from .watch import audit_variants, daily_watch

    def export(name, df):
        df.assign(mode=c.mode).to_parquet(folder / (name + ".parquet"), index=False)

    normalized = c.paths.normalized_dir / folder.name.removeprefix(".pending-")
    normalized.mkdir(parents=True, exist_ok=False)
    for key, table in tables.items():
        table.to_parquet(normalized / (key + ".parquet"), index=False)
    market = Market(tables, clock)
    updates, events = clusters(market, c)
    if not events:
        raise ValueError("No aligned events")
    print("G2 - market model, controls and impact windows", flush=True)
    impacts, summary = study(events, market, c)
    export("events", updates)
    export("event_impacts", impacts)
    export("study_summary", summary)
    export("graph_edges", tables["edges"])
    print("G3 - dated features and labelled outcomes", flush=True)
    x = build_features(market, c, updates, events)
    y = build_labels(x, market, c, events)
    x["model_version"] = "v3-features"
    export("features", x.drop(columns="headline"))
    export("outcomes", y)
    export("rotation_evidence", rotation_evidence(market, x, impacts))
    hypotheses = x[
        [
            "key",
            "cluster",
            "security_id",
            "decision_at",
            "evidence_ids",
            "edge_ids",
            "substitution",
            "contagion",
            "supply_effect",
            "client_effect",
            "regime_event",
        ]
    ].copy()
    hypotheses["alternative"] = "No identifiable benefit / cash"
    export("hypotheses", hypotheses)
    print("G4 - chronological models and uncertainty", flush=True)
    with threadpool_limits(limits=1):
        variants, stress_log = {}, []
        pred, memory, forecast = predict(x, y, market, c, variants=variants, stress_log=stress_log)
        variant_config = c.model_copy(
            update={"event": c.event.model_copy(update={"horizons_sessions": (1,)})}
        )
        variants["no_family"], _, _ = predict(
            without_family(x), y, market, variant_config, diagnostics=False
        )
    if stress_log:
        import pandas as pd

        export("stress_decisions", pd.concat(stress_log, ignore_index=True))
    days, monitor = daily_watch(market, c, updates, pred)
    export("event_days", days)
    stress_grid([c.policy.one_way_cost_bps, *c.policy.cost_stress_bps]).to_csv(
        folder / "stress_grid_simulated.csv", index=False
    )
    export("knowledge", memory)
    export("predictions", pred)
    decisions = pred.copy()
    decisions["rank"] = (
        decisions.loc[decisions.status == "Candidate"]
        .sort_values("security_id")
        .groupby(["cluster", "checkpoint", "horizon"])
        .expected_net.rank(ascending=False, method="first")
    )
    export("decisions", decisions)
    print("G5 - replay and paired evaluation", flush=True)
    pf, trades, stats, gate = evaluate(pred, market, c)
    if gate["alpha"] != "ALPHA_NOT_ESTABLISHED" and (
        not audit.get("full_universe", False)
        or y.loc[y.exit < clock.bounds(c.splits.holdout)[1], "quality"].ne("ok").any()
    ):
        gate["alpha"] = "ALPHA_NOT_ESTABLISHED"
    diagnostic = audit_variants(pred, variants, x, y, market, c, pf, trades)
    save(
        folder / "event_review.json",
        {
            "mode": c.mode,
            "monitor": monitor,
            "diagnostic": diagnostic,
            "stress": {k: v.get("unseen_family_stress", {}) for k, v in forecast.items()},
            "returns": {
                k: v["total"] for k, v in stats.items() if k.startswith(("M6@", "M6Rank@", "M2@"))
            },
        },
    )
    export("portfolio", pf)
    export("trades", trades)
    with duckdb.connect() as db:
        report = db.execute(
            "SELECT horizon,status,reason,count(*) AS n FROM pred GROUP BY ALL ORDER BY ALL"
        ).df()
        report.to_csv(folder / "coverage.csv", index=False)
    save(
        folder / "validation.json",
        {
            "mode": c.mode,
            "primary": gate,
            "forecasts": forecast,
            "books": stats,
            "skipped": ["CPCV/PBO optional", "No live execution"],
            "unfilled": int(trades.side.eq("unfilled").sum()) if len(trades) else 0,
        },
    )
    (folder / "report.md").write_text(report_text(c, gate, stats, forecast, audit), encoding="utf8")
    return gate


def execute(config, mode, audit_only=False):
    try:
        c = load_config(config, mode)
    except (ValueError, OSError, yaml.YAMLError) as e:
        typer.echo(f"CONFIG_ERROR {e}")
        raise typer.Exit(2)
    root = c.paths.artifacts_dir
    root.mkdir(parents=True, exist_ok=True)
    clock = Clock(c)
    tables, report = ingest(c, clock)
    blocked = bool(report["blockers"])
    report["status"] = (
        ("BLOCKED_DATA" if mode == "research" else "FIXTURE_ERROR") if blocked else "AUDIT_OK"
    )
    report["remediation"] = (
        "See DATA_ONBOARDING.md and data_templates. No fallback." if blocked else None
    )
    save(root / "data_audit.json", report)
    if blocked or audit_only:
        typer.echo(
            json.dumps(
                {
                    "status": report["status"],
                    "blockers": report["blockers"][:12],
                    "path": str(root / "data_audit.json"),
                }
            )
        )
        if blocked:
            raise typer.Exit(3 if mode == "research" else 4)
        return
    if mode == "research":
        seal = root / "holdout.json"
        try:
            with seal.open("x", encoding="utf8") as f:
                json.dump(
                    {
                        "plan": fingerprint(c),
                        "code_hash": source_version(),
                        "inputs": report["hashes"],
                        "opened_utc": str(datetime.now(UTC)),
                    },
                    f,
                )
        except FileExistsError:
            typer.echo("Final evaluation already opened. See holdout.json. No automatic retuning.")
            raise typer.Exit(4)
    run = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:7]
    folder = root / (".pending-" + run)
    folder.mkdir()
    try:
        save(folder / "data_audit.json", report)
        save(folder / "config.json", c.model_dump(mode="json"))
        gate = pipeline(c, clock, tables, report, folder)
        status = {
            "run_id": run,
            "mode": mode,
            "path": str(root / run),
            "software_status": "PIPELINE_PASSED",
            "research_status": "REAL_RESEARCH_COMPLETE" if mode == "research" else "SIMULATED_ONLY",
            "alpha_status": gate["alpha"],
        }
        versions = {
            k: importlib.metadata.version(k)
            for k in [
                "numpy",
                "pandas",
                "scikit-learn",
                "exchange-calendars",
                "scipy",
                "duckdb",
                "pyarrow",
                "networkx",
                "streamlit",
            ]
        }
        save(
            folder / "manifest.json",
            dict(
                **status,
                created_at=datetime.now(UTC),
                seed=c.seed,
                config_hash=fingerprint(c),
                code_hash=source_version(),
                raw_hashes=report["hashes"],
                packages=versions,
                python=sys.version,
                limitations=report["warnings"]
                + ["daily bars", "paper simulation", "no causal attribution"],
                artifacts={p.name: digest(p) for p in sorted(folder.iterdir())},
            ),
        )
        verify_manifest(folder, c)
        folder.rename(root / run)
        temp = root / (run + ".tmp")
        temp.write_text(run, encoding="utf8")
        os.replace(temp, root / "LATEST")
        typer.echo(json.dumps(status))
    except Exception as error:
        save(folder / "failure.json", {"type": type(error).__name__, "reason": str(error)})
        typer.echo(f"Failed {folder}: {error}", err=True)
        if os.environ.get("ROTATION_DEBUG"):
            raise
        raise typer.Exit(4)


@app.command()
def run(config: Annotated[Path, typer.Option()], mode: Annotated[str, typer.Option()]):
    execute(config, mode)


@app.command()
def audit(config: Annotated[Path, typer.Option()], mode: Annotated[str, typer.Option()]):
    execute(config, mode, True)


@app.command()
def stage(name: str, config: Annotated[Path, typer.Option()], mode: Annotated[str, typer.Option()]):
    """Recompute a verified stage and its dependent run atomically."""
    if name not in ["audit", "study", "features", "models", "replay", "report"]:
        raise typer.Exit(2)
    try:
        c = load_config(config, mode)
        root = c.paths.artifacts_dir
        verify_manifest(root / (root / "LATEST").read_text(encoding="utf8"), c)
    except (ValueError, OSError, KeyError) as error:
        typer.echo(str(error))
        raise typer.Exit(4)
    execute(config, mode, name == "audit")


if __name__ == "__main__":
    app()
