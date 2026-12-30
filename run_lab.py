"""S&P 500 Factor Lab CLI (CLAUDE.md §16).

Every command writes run_manifest.json, exits non-zero with a clear message when a guard fails,
and prints where its outputs are.
"""

from __future__ import annotations

import json
import sys

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="S&P 500 Factor Lab: Momentum + Low Vol on point-in-time S&P 500 members.")


def configure_stdio() -> None:
    """Print UTF-8 even when stdout/stderr is a file or a pipe. On Windows Python then defaults to cp1252,
    which cannot encode Thai (the coverage banner, Thai formula names) and crashed `build` after it had
    written its outputs."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "").replace("_", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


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


def _side_manifest(paths, name, command, fixture, cfg, started, outputs) -> None:
    """run_manifest for a command that has no run folder of its own: reports/manifests/<name>.json (latest call)."""
    p = paths.reports / "manifests" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    _manifest(p, command + (" --fixture" if fixture else ""), cfg, cfg.data.snapshot_id, started, outputs=outputs)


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
    from src.data.survivorship import build_survivorship

    surv = build_survivorship(cfg, paths)
    outs = {n: paths.processed / n for n in ("panel_dev.parquet", "universe.parquet", "calendar.parquet",
                                             "price_status.parquet", "build_manifest.json")}
    outs["coverage_report.csv"] = paths.reports / "coverage_report.csv"
    _manifest(paths.processed / "run_manifest.json", "build" + (" --fixture" if fixture else ""), cfg, sid,
              started, outputs=outs, determinism=bm["determinism"],
              extra={"holdout": bm["holdout"]})
    typer.echo(f"outputs: {paths.processed}")
    typer.echo(f"coverage: {paths.reports / 'coverage_report.html'}"
               + (f"  [banner: {summary['banner_text']}]" if summary["banner"] else ""))
    cov_txt = "n/a" if surv["exit_coverage"] is None else f"{surv['exit_coverage']:.3f}"
    typer.echo(f"survivorship: {paths.reports / 'survivorship.json'}  (exit coverage {cov_txt}"
               + ("; survivor-only sample" if surv["survivor_only"] else "") + ")")
    typer.echo(f"ticker map candidates for review: {paths.data / 'ticker_map_candidates.csv'}")
    typer.echo(f"quality flags: {paths.data / 'data_quality.csv'}")


def _guard_real(fixture: bool) -> None:
    """Real-data backtest/gates/agent refuse until the human checkpoints hold (CLAUDE.md §4)."""
    if fixture:
        return
    from src.checkpoints import CheckpointError, require_real_data_ready
    from src.paths import REPO

    try:
        require_real_data_ready(REPO)
    except CheckpointError as e:
        _fail(str(e) + "\n(use --fixture for the offline synthetic market)")


@app.command()
def backtest(
    period: str = typer.Option(..., "--period", help="train | validation"),
    methods: str = typer.Option("all", "--methods", help="all, or a comma list of methods"),
    config: str = typer.Option(None, "--config", help="config path (default experiment/fixture)"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Run S3-S11 for one period, write outputs, ledger rows, metrics.json."""
    if period not in ("train", "validation"):
        _fail("--period must be train or validation (the holdout has its own human-only command)")
    _guard_real(fixture)
    from src.engine import METHODS, EngineError, NotBuiltError, run_backtest
    from src.execution import AccountingError

    paths, cfg = _ctx(fixture, config)
    unknown = [] if methods == "all" else sorted({m.strip() for m in methods.split(",")} - set(METHODS))
    if unknown:
        _fail(f"unknown methods {', '.join(unknown)}; choose from {', '.join(METHODS)}. Nothing was run")
    try:
        res = run_backtest(cfg, paths, period, methods=methods, log=typer.echo)
    except NotBuiltError as e:
        _fail(f"{e}. Nothing was run and no trial was added")
    except (EngineError, AccountingError) as e:
        _fail(f"backtest failed (ledgered as invalid): {e}")
    g0 = res.metrics["g0"]
    typer.echo(f"run {res.run_id}: G0 {'PASS' if g0['pass'] else 'FAIL'}")
    typer.echo(f"outputs: {res.run_dir}  (metrics.json, run_manifest.json, *.parquet)")
    typer.echo(f"ledger: {paths.ledger}")
    if not g0["pass"]:
        _fail("G0 failed: the run is invalid (still counted as a trial). " + "; ".join(g0["notes"]), code=3)


STALE_WARNING = ("WARNING: these runs were not made on the current data (it changed, or a confirmed fix waits for "
                 "`build`); run `build` and both backtests again")


def _write_gates(cfg, paths, tr, va, command: str, fixture: bool, started: str):
    """gates.json, the diagnostics and their manifest for one run pair, whichever command asked for them."""
    from src.runs import write_gates_report

    out, report = write_gates_report(cfg, paths, tr, va, created_utc=started)
    diag = va["dir"] / "diagnostics_posthoc.json"
    _manifest(va["dir"] / "gates_run_manifest.json", command + (" --fixture" if fixture else ""), cfg,
              cfg.data.snapshot_id, started, outputs={"gates.json": out, "diagnostics_posthoc.json": diag},
              extra={"train_run_id": tr["run_id"], "validation_run_id": va["run_id"]})
    return out, diag, report


@app.command()
def gates(
    run: str = typer.Option(None, "--run", help="run id"),
    latest: bool = typer.Option(False, "--latest", help="use the latest run"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Evaluate gates G0-G4 from metrics.json (code decides)."""
    if not run and not latest:
        _fail("pass --run ID or --latest")
    _guard_real(fixture)
    from src.gates import explain
    from src.manifest import utc_now
    from src.runs import RunLookupError, is_stale, latest_pair

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        tr, va = latest_pair(paths, run)
    except RunLookupError as e:
        _fail(str(e))
    if is_stale(paths, va):
        typer.echo(STALE_WARNING)
    out, diag, report = _write_gates(cfg, paths, tr, va, "gates", fixture, started)
    for line in explain(report):
        typer.echo(line)
    typer.echo(f"gates written: {out}")
    typer.echo(f"diagnostics (added after the result was seen, never gated): {diag}")


@app.command()
def handtrace(
    date: str = typer.Option("2010-12-31", "--date"),
    n: int = typer.Option(3, "--n"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Export a hand-trace pack for n stocks at one rebalance date."""
    from src.engine import NotBuiltError
    from src.handtrace import HandTraceError, export_handtrace
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        out = export_handtrace(cfg, paths, date, n, log=typer.echo)
    except (HandTraceError, NotBuiltError) as e:
        _fail(str(e))
    _manifest(out / "run_manifest.json", f"handtrace --date {date} --n {n}" + (" --fixture" if fixture else ""),
              cfg, cfg.data.snapshot_id, started,
              outputs={p.name: p for p in sorted(out.glob("*.csv"))})
    typer.echo(f"hand trace written: {out}  (summary.csv, <id>_prices.csv, INSTRUCTIONS.md)")


@app.command()
def agent(
    fixture: bool = typer.Option(False, "--fixture"),
    provider: str = typer.Option(None, "--provider",
                                 help="anthropic (Claude) | openai (GPT) | mock; default: agent.provider in the config"),
):
    """Run the one-experiment agent demo on the validation period (Claude, GPT or the mock)."""
    if provider is not None and provider not in ("anthropic", "openai", "mock"):
        _fail(f"unknown --provider {provider!r}: use anthropic, openai or mock")
    _guard_real(fixture)
    from src.agent.runner import ProposalRejected, run_agent_demo
    from src.checkpoints import load_checks
    from src.engine import EngineError
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    checks = load_checks(paths.human_checks)
    try:
        res = run_agent_demo(cfg, paths, checks, log=typer.echo, provider=provider)
    except (ProposalRejected, EngineError) as e:
        _fail(f"proposal rejected: {e}")
    if res.mock:
        typer.echo(f"MOCK AGENT: the proposal came from config demo_default, not from an LLM ({res.why})")
    else:
        typer.echo(f"proposed by {res.source}; reviewed by {res.review.get('reviewer')}")
    typer.echo(f"experiment: {res.proposal['experiment']}  parent: {res.proposal['parent_run_id']}")
    typer.echo(f"variant run: {res.run_id}  memo check: {'ok' if res.memo_ok else 'REJECTED'}  "
               f"reviewer veto: {res.review['veto']} ({res.review.get('reason')})")
    typer.echo("G4: " + ("PASS" if res.g4["pass"] else "FAIL - not met: " + "; ".join(res.g4["reasons"])))
    typer.echo(f"outputs: {res.run_dir}  (memo.md, proposal.json, review.json, g4.json, metrics.json)")
    _manifest(res.run_dir / "agent_manifest.json", "agent" + (" --fixture" if fixture else ""), cfg,
              cfg.data.snapshot_id, started, outputs={n: res.run_dir / n for n in
                                                      ("metrics.json", "agent_input.json", "memo_template.md", "memo.md",
                                                       "memo_check.json", "proposal.json", "review.json", "g4.json")})
    from src.runs import latest_pair

    _write_gates(cfg, paths, *latest_pair(paths, res.proposal["parent_run_id"]), "agent", fixture, started)  # with G4


MODES = {"1": "view", "2": "demo", "3": "baseline", "4": "research"}
MODE_TEXT = {
    "view": "ดูผลจริงที่มีอยู่ (อ่านอย่างเดียว ไม่รันอะไรใหม่)",
    "demo": "รันเดโมด้วยข้อมูลจำลองตั้งแต่ต้น รวมวงจรวิจัยของ agent (ไม่ใช้เน็ต ไม่แตะข้อมูลจริง)",
    "baseline": "รัน baseline จริงจาก snapshot เดิม (ใช้คู่รันเดิมถ้า config ไม่เปลี่ยน)",
    "research": "รันวงจรวิจัยของ agent บนข้อมูลจริง: baseline, ค้นหาสูตร, ยืนยัน, รายงาน (เพิ่ม trial ใน ledger)",
}


def free_port(start: int = 8502, tries: int = 30) -> int:
    """First port from `start` that nothing listens on and that this process can bind."""
    import socket

    for p in range(start, start + tries):
        with socket.socket() as c:
            c.settimeout(0.2)
            if c.connect_ex(("127.0.0.1", p)) == 0:
                continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
        return p
    raise RuntimeError(f"no free port in {start}..{start + tries - 1}")


def _step(args: list[str]) -> None:
    import os
    import subprocess

    from src.paths import REPO

    typer.echo(f"\n> run_lab.py {' '.join(args)}")
    rc = subprocess.call([sys.executable, str(REPO / "run_lab.py"), *args], cwd=REPO, env=dict(os.environ))
    if rc != 0:
        _fail(f"step failed (exit {rc}): run_lab.py {' '.join(args)}")


def _show_runs(fixture: bool) -> None:
    from src.paths import get_paths
    from src.runs import RunLookupError, latest_pair

    paths = get_paths(fixture)
    try:
        tr, va = latest_pair(paths)
    except RunLookupError:
        _fail("ยังไม่มีผลจริงให้ดู: เลือกโหมด 3 (baseline) เพื่อรันจาก snapshot หรือโหมด 2 (demo) เพื่อลองกับข้อมูลจำลอง")
    gates_p = va["dir"] / "gates.json"
    typer.echo(f"\nผลที่หน้าเว็บจะแสดง ({'ข้อมูลจำลอง' if fixture else 'ข้อมูลจริง'}):")
    typer.echo(f"  train run      : {tr['run_id']}   ({tr['dir']})")
    typer.echo(f"  validation run : {va['run_id']}   ({va['dir']})")
    if gates_p.exists():
        g = json.loads(gates_p.read_text(encoding="utf-8"))
        typer.echo(f"  gates          : G0 {'PASS' if g['G0']['pass'] else 'FAIL'}, "
                   f"G1 MOM {'PASS' if g['G1']['mom']['pass'] else 'FAIL'}, "
                   f"G1 LV {'PASS' if g['G1']['lv']['pass'] else 'FAIL'}, G3a {'PASS' if g['G3a']['pass'] else 'FAIL'}")
    agents = sorted(p.parent.name for p in paths.runs.glob("*/proposal.json")
                    if json.loads(p.read_text(encoding="utf-8")).get("parent_run_id") == va["run_id"])
    typer.echo(f"  agent run      : {agents[-1] if agents else 'ยังไม่มีสำหรับ validation run นี้ (run_lab.py agent)'}")


def _launch(source: str, port: int, no_app: bool) -> None:
    import os
    import subprocess

    from src.paths import REPO

    if no_app:
        typer.echo("\n(--no-app: ไม่เปิดหน้าเว็บ)")
        return
    p = free_port(port)
    typer.echo(f"\nเปิดหน้าเว็บที่ http://localhost:{p}   (ปิดด้วย Ctrl+C ในหน้าต่างนี้)")
    env = {**os.environ, "FACTOR_LAB_APP_SOURCE": source}
    rc = subprocess.call([sys.executable, "-m", "streamlit", "run", str(REPO / "app.py"), "--server.port", str(p),
                          "--server.headless", "false", "--browser.gatherUsageStats", "false"], cwd=REPO, env=env)
    raise typer.Exit(rc)


@app.command("open")
def open_lab(
    mode: str = typer.Option(None, "--mode", help="view | demo | baseline | research; without it a menu asks"),
    yes: bool = typer.Option(False, "--yes", help="baseline: do not ask before adding ledger trials"),
    port: int = typer.Option(8502, "--port", help="first port to try for the web app"),
    no_app: bool = typer.Option(False, "--no-app", help="do the steps but do not start the web app"),
    force: bool = typer.Option(False, "--force", help="baseline: run a new pair even when one with this config "
                                                      "and snapshot exists"),
):
    """One entry point: 1 view real results, 2 demo on synthetic data from scratch, 3 new real baseline."""
    if mode is None:
        typer.echo("S&P 500 Factor Lab — เลือกสิ่งที่จะทำ")
        for k, m in MODES.items():
            typer.echo(f"  {k}) {MODE_TEXT[m]}")
        mode = MODES.get(typer.prompt("พิมพ์ 1, 2, 3 หรือ 4").strip(), "")
    mode = MODES.get(mode, mode)
    if mode not in MODE_TEXT:
        _fail("mode must be view, demo, baseline or research (or 1, 2, 3, 4)")
    typer.echo(f"\nโหมด: {MODE_TEXT[mode]}")
    if mode == "view":
        _show_runs(fixture=False)
        _launch("real", port, no_app)
    elif mode == "demo":
        for args in (["fetch", "--fixture"], ["build", "--fixture"],
                     ["research", "--fixture", "--provider", "mock"],          # baseline, gates and the agent loop
                     ["agent", "--fixture", "--provider", "mock"], ["breakdown", "--fixture"]):
            _step(args)
        _show_runs(fixture=True)
        _launch("fixture", port, no_app)
    elif mode == "research":
        _guard_sections(False, RESEARCH_SECTIONS)
        if not yes and not typer.confirm("รันวงจรวิจัยบนข้อมูลจริง ทุกสูตรที่ทดสอบถูกนับเป็น trial ใน ledger "
                                         "และใช้เวลาหลายนาที ทำต่อไหม?", default=False):
            _fail("ยกเลิกแล้ว ไม่ได้รันอะไร", code=1)
        _step(["research", "--yes"])
        _step(["breakdown"])
        _show_runs(fixture=False)
        _launch("real", port, no_app)
    else:
        _guard_real(False)
        from src.runs import reusable_pair, unbuilt_changes

        paths, cfg = _ctx(False)
        pair = None if force else reusable_pair(paths, cfg)
        if pair is not None:
            typer.echo(f"ใช้คู่รันเดิม {pair[0]['run_id']} / {pair[1]['run_id']} เพราะ config และ snapshot ไม่เปลี่ยน "
                       "จึงไม่เพิ่ม trial ใน ledger (ใส่ --force ถ้าต้องการรันคู่ใหม่)")
            steps = [["gates", "--latest"], ["breakdown"]]
        else:
            if not yes and not typer.confirm("รัน backtest จริง train และ validation ใหม่ ทุกครั้งจะถูกนับเป็น trial ใน "
                                             "ledger (ทำให้ DSR เข้มขึ้น) และใช้เวลาหลายนาที ทำต่อไหม?", default=False):
                _fail("ยกเลิกแล้ว ไม่ได้รันอะไร", code=1)
            steps = [["backtest", "--period", "train"], ["backtest", "--period", "validation"],
                     ["gates", "--latest"], ["breakdown"]]
            if unbuilt_changes(paths):
                steps.insert(0, ["build"])
        for args in steps:
            _step(args)
        _show_runs(fixture=False)
        _launch("real", port, no_app)


def _guard_sections(fixture: bool, sections: tuple[str, ...]) -> None:
    """Real data: the usual checkpoints AND every named addendum in prereg.md at tag prereg-v1."""
    _guard_real(fixture)
    if fixture:
        return
    from src.checkpoints import CheckpointError, require_prereg_sections
    from src.paths import REPO

    try:
        require_prereg_sections(REPO, sections)
    except CheckpointError as e:
        _fail(str(e) + "\n(use --fixture for the offline synthetic market)")


@app.command()
def walkforward(fixture: bool = typer.Option(False, "--fixture")):
    """E6.1: each year pick the weighting method with the best net Sharpe so far, hold it next year; gate WF.
    Reads the latest run pair's monthly returns; one ledger row per pair, a second call adds nothing."""
    _guard_sections(fixture, ("Addendum E6",))
    from src.eval.walkforward import walk_forward
    from src.manifest import utc_now
    from src.runs import RunLookupError, is_stale, latest_pair

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        tr, va = latest_pair(paths)
    except RunLookupError as e:
        _fail(str(e))
    if is_stale(paths, va):
        _fail(STALE_WARNING)
    try:
        res = walk_forward(cfg, paths, tr, va)
    except (ValueError, KeyError, OSError) as exc:
        _fail(str(exc))
    for y in res["test_years"]:
        typer.echo(f"  {y}: {res['chosen'][y]}")
    g = res["gate"]
    typer.echo("WF walk-forward choice beats static: " + ("PASS" if g["pass"] else "FAIL - not met: "
                                                          + "; ".join(g["reasons"])))
    d = res["dir"]
    if res["reused"]:
        typer.echo("(stored result of this run pair; nothing new was written)")
    else:
        _manifest(d / "run_manifest.json", "walkforward" + (" --fixture" if fixture else ""), cfg,
                  cfg.data.snapshot_id, started, outputs={"result.json": d / "result.json"},
                  extra={"train_run_id": tr["run_id"], "validation_run_id": va["run_id"]})
    typer.echo(f"outputs: {d}  (result.json); ledger: {paths.ledger}")


RESEARCH_SECTIONS = ("Addendum E5", "Addendum E6", "Addendum E7")
STEP_TH = {"data_check": "ตรวจข้อมูล", "baseline": "baseline และ gates", "mine": "วนรอบค้นหาสูตร",
           "placebo": "สูตรสุ่มเทียบ", "confirm": "ยืนยันบน validation", "walkforward": "walk-forward",
           "report": "รายงาน"}
STATUS_TH = {"done": "เสร็จ", "skipped": "ข้าม", "failed": "ล้ม"}


@app.command()
def research(
    provider: str = typer.Option(None, "--provider",
                                 help="anthropic (Claude) | openai (GPT) | mock; default: agent.provider in the config"),
    rounds: int = typer.Option(None, "--rounds", help="mining rounds this session (default research.rounds)"),
    resume: str = typer.Option(None, "--resume", help="session id, or `latest` for the newest unfinished session"),
    yes: bool = typer.Option(False, "--yes", help="real data: do not ask before adding ledger trials"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """E7 research loop: data check, baseline, propose/critique/test/learn rounds, placebo, validation confirm,
    walk-forward, report. A finished step never runs again; --resume continues a session."""
    if provider is not None and provider not in ("anthropic", "openai", "mock"):
        _fail(f"unknown --provider {provider!r}: use anthropic, openai or mock")
    _guard_sections(fixture, RESEARCH_SECTIONS)
    from src.checkpoints import load_checks
    from src.manifest import utc_now
    from src.research.loop import ResearchError, load_state, run_research

    if not fixture and not yes and not resume and not typer.confirm(
            "รันวงจรวิจัยบนข้อมูลจริง ทุกสูตรที่ทดสอบถูกนับเป็น trial ใน ledger ทำต่อไหม?", default=False):
        _fail("ยกเลิกแล้ว ไม่ได้รันอะไร", code=1)
    started = utc_now()
    paths, cfg = _ctx(fixture)
    typer.echo("วงจรวิจัยของ agent (" + ("ข้อมูลจำลอง" if fixture else "ข้อมูลจริง") + ")")
    try:
        d = run_research(cfg, paths, load_checks(paths.human_checks), provider=provider, rounds=rounds,
                         resume=resume, log=typer.echo)
    except ResearchError as e:
        _fail(str(e))
    st = load_state(d)
    if st["mock"]:
        typer.echo(f"MOCK: บทบาท AI ทั้งหมดเป็นตัวจำลอง ไม่ได้เรียก LLM ({st['why_mock']})")
    else:
        typer.echo(f"proposer {st['proposer']}; critic {st['critic']}; analyst {st['analyst']}")
    from src.research.loop import STEPS

    for name in STEPS:
        s = st["steps"][name]
        why = s["detail"].get("reason", "") if s["status"] == "skipped" else ""
        typer.echo(f"  {STEP_TH.get(name, name)}: {STATUS_TH.get(s['status'], s['status'])}" + (f" ({why})" if why else ""))
    mine = st["steps"]["mine"]["detail"]
    typer.echo(f"สูตรที่ทดสอบ {mine['n_candidates']} สูตร ผ่าน G5 {mine['n_passed']} สูตร ถูกผู้วิจารณ์ยับยั้ง {mine['n_vetoed']} สูตร; "
               f"LLM cost {mine['spent_usd']:.4f} USD")
    outs = {n: d / n for n in ("state.json", "trace.jsonl", "lessons.md", "report.md") if (d / n).exists()}
    _manifest(d / "run_manifest.json", "research" + (" --fixture" if fixture else ""), cfg, cfg.data.snapshot_id,
              started, outputs=outs, extra={"session_id": st["session_id"]})
    typer.echo(f"outputs: {d}  (report.md, state.json, trace.jsonl, lessons.md); ledger: {paths.ledger}")


@app.command()
def breakdown(fixture: bool = typer.Option(False, "--fixture")):
    """Backfill by_year.csv, w_mom.parquet and stock_returns.parquet for existing runs (the files the app's
    per-year view and month trace read). Reads run files and the dev panel only; never a new trial."""
    from src.eval.by_year import write_by_year
    from src.eval.trace_files import backfill_trace_files
    from src.manifest import utc_now
    from src.runs import is_stale, list_runs

    started = utc_now()
    paths, cfg = _ctx(fixture)
    stale = {r["run_id"] for r in list_runs(paths) if is_stale(paths, r)}
    runs = [d for d in sorted(paths.runs.glob("*"))
            if (d / "quintile_returns.parquet").exists() and (d / "run_manifest.json").exists()]
    md, n_trace = None, 0
    for d in runs:
        write_by_year(d)
        if d.name in stale:       # its prices are gone: only the file that needs no prices can be recreated
            n_trace += len(backfill_trace_files(d, None))
            if not (d / "stock_returns.parquet").exists():
                typer.echo(f"  {d.name}: made on other data than the current panel; stock_returns.parquet not written")
        elif not ((d / "w_mom.parquet").exists() and (d / "stock_returns.parquet").exists()):
            if md is None:
                from src.engine import load_dev_data

                md = load_dev_data(cfg, paths)
            n_trace += len(backfill_trace_files(d, md))
    _side_manifest(paths, "breakdown", "breakdown", fixture, cfg, started,
                   {f"{d.name}/by_year.csv": d / "by_year.csv" for d in runs})
    typer.echo(f"by_year.csv written for {len(runs)} runs; {n_trace} trace files backfilled under {paths.runs}")


mine_app = typer.Typer(no_args_is_help=True,
                       help="E5 AI factor mining: formulas in a restricted language, judged by gate G5 on train.")
app.add_typer(mine_app, name="mine")


def _guard_mining(fixture: bool) -> None:
    """Real-data mining: the usual checkpoints AND an approved `Addendum E5` in prereg.md at tag prereg-v1."""
    _guard_real(fixture)
    if fixture:
        return
    from src.checkpoints import CheckpointError, require_prereg_section
    from src.paths import REPO

    try:
        require_prereg_section(REPO, "Addendum E5")
    except CheckpointError as e:
        _fail(str(e) + "\n(use --fixture for the offline synthetic market)")


def _echo_candidates(df) -> None:
    for r in df.to_dict("records"):
        if r["status"] == "evaluated":
            verdict = "G5 PASS" if r["g5_pass"] else "G5 FAIL - not met: " + r["g5_reasons"]
            typer.echo(f"  {r['expr']}  ->  {verdict}")
        else:
            typer.echo(f"  {r['expr']}  ->  {r['status']}: {r['reason']}")


@mine_app.command("eval")
def mine_eval(
    expr: list[str] = typer.Option(..., "--expr", help="a formula, e.g. \"-ts_sum(ret, 21)\"; repeat for more"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Evaluate your own formulas on train (each one is a ledger trial)."""
    _guard_mining(fixture)
    from src.engine import EngineError
    from src.manifest import utc_now
    from src.mining.pipeline import MiningError, evaluate_expressions

    started = utc_now()
    paths, cfg = _ctx(fixture)
    items = [{"expr": e, "hypothesis": "", "rationale": "", "source": "human"} for e in expr]
    try:
        df = evaluate_expressions(cfg, paths, items, actor="human", log=typer.echo)
    except (MiningError, EngineError) as e:
        _fail(str(e))
    d = df.attrs["session_dir"]
    _echo_candidates(df)
    _manifest(d / "run_manifest.json", "mine eval" + (" --fixture" if fixture else ""), cfg, cfg.data.snapshot_id,
              started, outputs={n: d / n for n in ("candidates.csv", "series.csv", "session.json")})
    typer.echo(f"outputs: {d}  (candidates.csv, series.csv, session.json)")
    typer.echo(f"ledger: {paths.ledger}")


@mine_app.command("run")
def mine_run(
    provider: str = typer.Option(None, "--provider",
                                 help="anthropic (Claude) | openai (GPT) | mock; default: agent.provider in the config"),
    rounds: int = typer.Option(None, "--rounds", help="rounds this session (default mining.rounds)"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Let the AI propose formulas in rounds; each one is scored on train and judged by G5."""
    if provider is not None and provider not in ("anthropic", "openai", "mock"):
        _fail(f"unknown --provider {provider!r}: use anthropic, openai or mock")
    _guard_mining(fixture)
    import pandas as pd

    from src.checkpoints import load_checks
    from src.engine import EngineError
    from src.manifest import utc_now
    from src.mining.miner import run_mining
    from src.mining.pipeline import MiningError
    from src.mining.store import read_session

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        d = run_mining(cfg, paths, load_checks(paths.human_checks), provider=provider, rounds=rounds, log=typer.echo)
    except (MiningError, EngineError) as e:
        _fail(str(e))
    s = json.loads((d / "session.json").read_text(encoding="utf-8"))
    if s["mock"]:
        typer.echo(f"MOCK MINER: formulas came from config mining.mock_expressions, not from an LLM ({s['why_mock']})")
    else:
        typer.echo(f"formulas proposed by {s['source']}")
    rows, _ = read_session(d)
    if rows:
        _echo_candidates(pd.DataFrame(rows))
    typer.echo(f"stopped: {s['stopped']}; rounds {s['rounds_done']}; candidates {s['n_candidates']}; "
               f"G5 passed {s['n_passed']}; LLM cost {s['spent_usd']:.4f} USD")
    _manifest(d / "run_manifest.json", "mine run" + (" --fixture" if fixture else ""), cfg, cfg.data.snapshot_id,
              started, outputs={n: d / n for n in ("candidates.csv", "series.csv", "session.json") if (d / n).exists()})
    typer.echo(f"outputs: {d}  (candidates.csv, series.csv, session.json)")
    typer.echo(f"ledger: {paths.ledger}")


@mine_app.command("placebo")
def mine_placebo(fixture: bool = typer.Option(False, "--fixture")):
    """E6.2 placebo controls: G5p (permutation placebo) for every G5 passer, and the G5 pass rate of random
    formulas. Each is computed and ledgered once per snapshot (experiment_type mined_placebo, not G5 trials)."""
    _guard_sections(fixture, ("Addendum E5", "Addendum E6"))
    from src.engine import EngineError
    from src.manifest import utc_now
    from src.mining.pipeline import MiningError, prepare
    from src.mining.placebo import g5p_for_passers, placebo_dir, random_placebo

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        ctx = prepare(cfg, paths, log=typer.echo)
        perms = g5p_for_passers(cfg, paths, ctx, log=typer.echo)
        rnd = random_placebo(cfg, paths, ctx, log=typer.echo)
    except (MiningError, EngineError) as e:
        _fail(str(e))
    typer.echo(f"G5p: {sum(bool(x['pass']) for x in perms)} of {len(perms)} G5 passers beat their permutations")
    typer.echo(f"random formulas: {rnd['n_g5_pass']} of {rnd['n']} pass G5 (the pass rate of blind search)")
    d = placebo_dir(paths, cfg.data.snapshot_id)
    d.mkdir(parents=True, exist_ok=True)
    _manifest(d / "run_manifest.json", "mine placebo" + (" --fixture" if fixture else ""), cfg, cfg.data.snapshot_id,
              started, outputs={f.name: f for f in sorted(d.glob("*.json")) if f.name != "run_manifest.json"})
    typer.echo(f"outputs: {d}; ledger: {paths.ledger}")


@mine_app.command("confirm")
def mine_confirm(fixture: bool = typer.Option(False, "--fixture")):
    """Freeze the G5 shortlist by hash and check it on validation, once per shortlist. A formula needs G5 and
    G5p; G5p is computed first for any passer that lacks it."""
    _guard_sections(fixture, ("Addendum E5", "Addendum E6"))
    from src.engine import EngineError
    from src.manifest import utc_now
    from src.mining.confirm import ConfirmRefused, confirm
    from src.mining.pipeline import MiningError, prepare
    from src.mining.placebo import g5p_for_passers

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        g5p_for_passers(cfg, paths, prepare(cfg, paths, log=typer.echo), log=typer.echo)
        res = confirm(cfg, paths, log=typer.echo)
    except (ConfirmRefused, MiningError, EngineError) as e:
        _fail(str(e))
    for it in res["items"]:
        typer.echo(f"  {it['expr']}  ->  " + ("CONFIRMED on validation" if it["confirmed"]
                                              else "NOT CONFIRMED - not met: " + "; ".join(it["reasons"])))
    d = res["dir"]
    _manifest(d / "run_manifest.json", "mine confirm" + (" --fixture" if fixture else ""), cfg, cfg.data.snapshot_id,
              started, outputs={n: d / n for n in ("shortlist.json", "result.json", "series.csv")})
    typer.echo(f"outputs: {d}  (shortlist.json, result.json, series.csv); ledger: {paths.ledger}")


@mine_app.command("report")
def mine_report(
    expr: list[str] = typer.Option(None, "--expr", help="formula(s) to report; default: every G5 passer"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Alphalens report (train period, no costs) for G5 passers or given formulas. Not a new trial."""
    _guard_mining(fixture)
    from src.engine import EngineError
    from src.manifest import utc_now
    from src.mining.alphalens_report import export_alphalens
    from src.mining.dsl import DSLError, ast_hash, parse, validate
    from src.mining.pipeline import MiningError, prepare
    from src.mining.store import passed

    started = utc_now()
    paths, cfg = _ctx(fixture)
    exprs = list(expr or []) or passed(paths, cfg.data.snapshot_id, cfg.mining)["expr"].tolist()
    if not exprs:
        _fail("no formula has passed G5 on this snapshot; pass --expr to report a formula anyway")
    try:
        nodes = []
        for e in exprs:
            n = parse(e)
            validate(n, cfg.mining)
            nodes.append((e, n))
        ctx = prepare(cfg, paths, log=typer.echo)
    except (DSLError, MiningError, EngineError) as e:
        _fail(str(e))
    root = paths.runs / "mining_reports"
    for e, n in nodes:
        d = root / ast_hash(n)
        files = export_alphalens(ctx, n, d)
        _manifest(d / "run_manifest.json", "mine report" + (" --fixture" if fixture else ""), cfg,
                  cfg.data.snapshot_id, started, outputs={f.name: f for f in files}, extra={"expr": e})
        typer.echo(f"  {e}  ->  alphalens report: {d}")


@app.command("readme-table")
def readme_table(fixture: bool = typer.Option(False, "--fixture", help="print the block for the fixture; never writes")):
    """Rewrite the results block of README.md from the latest run pair, gates, survivorship and research session.
    Reads run files only (train and validation); not a trial. With --fixture it only prints the block."""
    from src.manifest import utc_now
    from src.paths import REPO
    from src.research.readme import readme_results_block, update_readme
    from src.runs import RunLookupError

    paths, cfg = _ctx(fixture)
    try:
        started = utc_now()
        block = readme_results_block(cfg, paths)
    except RunLookupError as e:
        _fail(str(e))
    if fixture:
        typer.echo(block)
        typer.echo("(fixture: README.md is not written)")
        return
    try:
        changed = update_readme(REPO / "README.md", block)
    except ValueError as e:
        _fail(str(e))
    _side_manifest(paths, "readme_table", "readme-table", fixture, cfg, started, {"README.md": REPO / "README.md"})
    typer.echo(f"README.md results block {'updated' if changed else 'already up to date'}")


@app.command()
def datacheck(
    fixture: bool = typer.Option(False, "--fixture"),
    accept: bool = typer.Option(False, "--accept-proposed", help="human only: append the `propose` rows of the file you "
                                                                 "reviewed to overrides.csv and ticker_map.csv"),
):
    """Compare price fields with each other and write data/data_fixes_proposed.csv for review. Reads the built
    development panel only; changes no data, runs no backtest, adds no trial."""
    import pandas as pd

    from src.data.checks import accept_proposals, load_identity, propose_fixes
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    if accept:
        files = [paths.data / n for n in ("data_fixes_proposed.csv", "overrides.csv", "ticker_map.csv")]
        if not files[0].exists():
            _fail(f"{files[0]} not found; run `datacheck` first and read it")
        try:
            n_ov, n_map = accept_proposals(*files)
        except ValueError as e:
            _fail(str(e))
        _side_manifest(paths, "datacheck", "datacheck --accept-proposed", fixture, cfg, started,
                       {f.name: f for f in files})
        typer.echo(f"added {n_ov} rows to overrides.csv and {n_map} to ticker_map.csv; earlier rows are unchanged")
        typer.echo("next: run `build`, then both backtests" if n_ov + n_map else "nothing to add")
        return
    if not (paths.processed / "panel_dev.parquet").exists():
        _fail(f"no processed panel at {paths.processed}; run `build` first")
    from src.data.build_panel import MARKET_IDS, BuildError, load_overrides

    try:
        ov = load_overrides(paths.data / "overrides.csv")
    except BuildError as e:
        _fail(str(e))
    ov = ov[ov["field"] == "event_return"]
    panel = pd.read_parquet(paths.processed / "panel_dev.parquet")
    panel = panel[(panel["date"] <= cfg.dev_end) & ~panel["id"].isin(MARKET_IDS)]
    uni = pd.read_parquet(paths.processed / "universe.parquet")
    try:
        out = propose_fixes(panel, uni[uni["date"] <= cfg.dev_end], load_identity(paths.data / "identity_notes.csv"),
                            cfg.dev_end, decided=set(zip(ov["id"], ov["date"], strict=True)))
    except ValueError as e:
        _fail(str(e))
    dst = paths.data / "data_fixes_proposed.csv"
    with dst.open("w", encoding="utf-8", newline="") as fh:
        out.to_csv(fh, index=False, lineterminator="\n")
    for s in ("propose", "review"):
        typer.echo(f"  {s}: {int((out['status'] == s).sum())}")
    _side_manifest(paths, "datacheck", "datacheck", fixture, cfg, started, {dst.name: dst})
    typer.echo(f"proposals: {dst}")
    typer.echo("No data was changed. Read the file and delete the `propose` rows you do not accept, then run "
               "`datacheck --accept-proposed` to add the rest to overrides.csv and ticker_map.csv, and `build`.")


tickermap_app = typer.Typer(no_args_is_help=True,
                            help="Group the rename candidates for review. Only the human edits data/ticker_map.csv.")
app.add_typer(tickermap_app, name="tickermap")


@tickermap_app.command("suggest")
def tickermap_suggest(fixture: bool = typer.Option(False, "--fixture")):
    """Write data/ticker_map_suggested.csv: the candidates of `build`, grouped by how much a mapping could gain."""
    import pandas as pd

    from src.data.tickermap import suggest
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    src = paths.data / "ticker_map_candidates.csv"
    if not src.exists():
        _fail(f"{src} not found; run `build` first")
    out = suggest(pd.read_csv(src))
    dst = paths.data / "ticker_map_suggested.csv"
    with dst.open("w", encoding="utf-8", newline="") as fh:
        out.to_csv(fh, index=False, lineterminator="\n")
    _side_manifest(paths, "tickermap_suggest", "tickermap suggest", fixture, cfg, started, {dst.name: dst})
    counts = out["group"].value_counts()
    for g in ("one_to_one", "many", "no_gain"):
        typer.echo(f"  {g}: {int(counts.get(g, 0))}")
    typer.echo(f"suggestions: {dst}")
    typer.echo("ticker_map.csv is not touched: copy the rows you confirm by hand (columns old,new,date,note), "
               "then re-run `build`. Prices alone cannot tell a rename from a swap of two companies.")


forward_app = typer.Typer(no_args_is_help=True,
                          help="E7.5 forward test: record this month's target portfolios, score them later. "
                               "Only after the holdout has been opened; never gated.")
app.add_typer(forward_app, name="forward")


def _forward_fetcher(fixture: bool, paths, cfg):
    from src.forward import fixture_fetcher, yahoo_fetcher

    if fixture:
        return fixture_fetcher(paths)
    return yahoo_fetcher(cfg, paths.forward / "_prices", log=typer.echo)


@forward_app.command("record")
def forward_record(
    as_of: str = typer.Option(None, "--as-of", help="last date to use (default: today); the record is dated by "
                                                    "the last trading day with prices"),
    fixture: bool = typer.Option(False, "--fixture"),
):
    """Record the month's targets (Momentum Q5, Low Vol Q5, static mix, confirmed formulas) once."""
    _guard_sections(fixture, ("Addendum E7",))
    from src.forward import ForwardRefused, record
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        d = record(cfg, paths, _forward_fetcher(fixture, paths, cfg), as_of=as_of, log=typer.echo)
    except ForwardRefused as e:
        _fail(f"forward record refused: {e}")
    _manifest(d / "run_manifest.json", "forward record" + (" --fixture" if fixture else ""), cfg,
              cfg.data.snapshot_id, started, outputs={n: d / n for n in ("targets.csv", "members.csv", "meta.json")})
    typer.echo(f"outputs: {d}  (targets.csv, members.csv, meta.json); forward ledger: {paths.forward / 'ledger.csv'}")


@forward_app.command("score")
def forward_score(fixture: bool = typer.Option(False, "--fixture")):
    """Realised return of each recorded month that has a later record, vs equal-weight members and SPY."""
    _guard_sections(fixture, ("Addendum E7",))
    from src.forward import ForwardRefused, score
    from src.manifest import utc_now

    started = utc_now()
    paths, cfg = _ctx(fixture)
    try:
        out = score(cfg, paths, _forward_fetcher(fixture, paths, cfg), log=typer.echo)
    except ForwardRefused as e:
        _fail(f"forward score refused: {e}")
    _side_manifest(paths, "forward_score", "forward score", fixture, cfg, started,
                   {"scores.csv": paths.forward / "scores.csv"})
    for r in out.to_dict("records"):
        typer.echo(f"  {r['month']} {r['portfolio']}: {100 * r['ret']:.2f}% (equal-weight members "
                   f"{100 * r['ew_ret']:.2f}%, SPY {100 * r['spy_ret']:.2f}%), month {r['n_months_so_far']}")
    typer.echo(f"outputs: {paths.forward / 'scores.csv'}  (not a gate; reported with the number of months observed)")


@app.command()
def holdout(plan: str = typer.Option(..., "--plan", help="holdout_plan.md")):
    """Open the sealed holdout once (human only)."""
    from src.holdout import HoldoutRefused, run_holdout_command
    from src.manifest import utc_now
    from src.paths import REPO

    started = utc_now()
    paths, cfg = _ctx(False)
    try:
        out = run_holdout_command(plan, repo=REPO, paths=paths, log=typer.echo)
    except HoldoutRefused as e:
        _fail(f"holdout refused: {e}")
    _manifest(out / "run_manifest.json", f"holdout --plan {plan}", cfg, cfg.data.snapshot_id, started,
              outputs={p.name: p for p in sorted(out.iterdir()) if p.is_file()})
    typer.echo(f"holdout report: {out}  (summary.md, metrics_*.json, quarterly_returns.csv); lock: {paths.holdout_lock}")


if __name__ == "__main__":
    configure_stdio()
    sys.exit(app())
