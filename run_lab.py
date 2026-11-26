"""S&P 500 Factor Lab CLI (CLAUDE.md §16).

Every command writes run_manifest.json, exits non-zero with a clear message when a guard fails,
and prints where its outputs are.
"""

from __future__ import annotations

import sys

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="S&P 500 Factor Lab: Momentum + Low Vol on point-in-time S&P 500 members.")


def _fail(msg: str, code: int = 2) -> None:
    typer.echo(f"ERROR: {msg}", err=True)
    raise typer.Exit(code)


def _ctx(fixture: bool, config: str | None = None):
    from src.config import ConfigError, load_config
    from src.paths import get_paths

    paths = get_paths(fixture)
    try:
        cfg = load_config(config or paths.config)
    except ConfigError as e:
        _fail(str(e))
    return paths, cfg


def _manifest(path, command, cfg, snapshot_id, started, outputs=None, determinism=None, extra=None):
    from src.config import config_hash
    from src.manifest import write_run_manifest
    from src.paths import REPO

    write_run_manifest(path, command=command, cfg_dump=cfg.model_dump(mode="json"), cfg_hash=config_hash(cfg),
                       snapshot_id=snapshot_id, seed=cfg.seed, started_utc=started, outputs=outputs or {},
                       determinism=determinism or {}, repo_root=REPO, extra=extra)


@app.command()
def fetch(fixture: bool = typer.Option(False, "--fixture", help="Write the offline synthetic snapshot.")):
    """Download raw data (constituents, prices, ^GSPC, SPY, DTB3, French Mom) into a snapshot."""
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    if fixture:
        from tests.fixtures.make_synthetic import make_synthetic

        snap = make_synthetic(paths.root, seed=cfg.seed)
        sid = "fixture"
    else:
        from src.data.fetch import FetchError, fetch_real

        try:
            sid = fetch_real(cfg, paths.data, log=typer.echo)
        except FetchError as e:
            _fail(str(e))
        snap = paths.snapshot_dir(sid)
    _manifest(snap / "run_manifest.json", "fetch" + (" --fixture" if fixture else ""), cfg, sid, started,
              outputs={"manifest.json": snap / "manifest.json"})
    typer.echo(f"snapshot written: {snap}")
    if not fixture:
        typer.echo(f"next: set data.snapshot_id: {sid} in {paths.config}, then run `build`")


@app.command()
def build(fixture: bool = typer.Option(False, "--fixture", help="Build from the synthetic snapshot.")):
    """Build calendar, universe, panel, quality flags, price status, holdout split and coverage."""
    from src.data.build_panel import BuildError
    from src.data.build_panel import build as build_panel
    from src.data.coverage import build_coverage
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    sid = "fixture" if fixture else cfg.data.snapshot_id
    if not sid:
        _fail(f"data.snapshot_id is not set in {paths.config}; run `fetch` first and pin the snapshot")
    if not paths.snapshot_dir(sid).exists():
        _fail(f"snapshot_id {sid}: not found at {paths.snapshot_dir(sid)}")
    try:
        bm = build_panel(cfg, paths, sid, log=typer.echo)
    except BuildError as e:
        _fail(str(e))
    summary = build_coverage(cfg, paths)
    outs = {n: paths.processed / n for n in ("panel_dev.parquet", "universe.parquet", "calendar.parquet",
                                             "price_status.parquet", "build_manifest.json")}
    outs["coverage_report.csv"] = paths.reports / "coverage_report.csv"
    _manifest(paths.processed / "run_manifest.json", "build" + (" --fixture" if fixture else ""), cfg, sid,
              started, outputs=outs, determinism=bm["determinism"],
              extra={"holdout": bm["holdout"]})
    typer.echo(f"outputs: {paths.processed}")
    typer.echo(f"coverage: {paths.reports / 'coverage_report.html'}"
               + (f"  [banner: {summary['banner_text']}]" if summary["banner"] else ""))
    typer.echo(f"ticker map candidates for review: {paths.data / 'ticker_map_candidates.csv'}")
    typer.echo(f"quality flags: {paths.data / 'data_quality.csv'}")


@app.command()
def backtest(
    period: str = typer.Option(..., "--period", help="train | validation"),
    methods: str = typer.Option("all", "--methods", help="all, or a comma list of methods"),
    config: str = typer.Option(None, "--config", help="config path (default experiment/fixture)"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Run S3-S11 for one period, write outputs, ledger rows, metrics.json."""
    _fail("backtest is not implemented yet")


@app.command()
def gates(
    run: str = typer.Option(None, "--run", help="run id"),
    latest: bool = typer.Option(False, "--latest", help="use the latest run"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Evaluate gates G0-G4 from metrics.json (code decides)."""
    _fail("gates is not implemented yet")


@app.command()
def handtrace(
    date: str = typer.Option("2010-12-31", "--date"),
    n: int = typer.Option(3, "--n"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Export a hand-trace pack for n stocks at one rebalance date."""
    _fail("handtrace is not implemented yet")


@app.command()
def agent(fixture: bool = typer.Option(False, "--fixture")):
    """Run the one-experiment agent demo on the validation period."""
    _fail("agent is not implemented yet")


@app.command()
def holdout(plan: str = typer.Option(..., "--plan", help="holdout_plan.md")):
    """Open the sealed holdout once (human only)."""
    _fail("holdout is not implemented yet")


if __name__ == "__main__":
    sys.exit(app())
