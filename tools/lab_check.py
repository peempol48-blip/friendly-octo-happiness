"""Verify the current baseline and write an offline Thai report. No new trading trials or network calls."""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import config_hash, load_config
from src.engine import INVESTABLE, build_portfolios, load_dev_data
from src.execution import simulate
from src.gates import evaluate_gates
from src.manifest import sha256_file
from src.paths import get_paths
from src.runs import latest_pair, load_metrics
from tools.portfolio_folds import evaluate
from tools.readiness_ai import audit, verify_rollup
from tools.season_readiness import check_pair, observations, summarize, verify_build
from tools.yearly_review import annual_table, comparison, monthly_observations, walk_forward


def audit_gates(cfg, pair):
    train, validation = pair
    d = validation["dir"]
    path = d / "gates.json"
    manifest = json.loads((d / "gates_run_manifest.json").read_text(encoding="utf8"))
    if manifest["outputs"].get("gates.json") != sha256_file(path):
        raise ValueError("Gate file changed")
    saved = json.loads(path.read_text(encoding="utf8"))
    expected = evaluate_gates(cfg, load_metrics(train["dir"]), load_metrics(d))
    for key in ("train_run_id", "validation_run_id", "G0", "G1", "G3a", "G3b"):
        if expected[key] != saved.get(key):
            raise ValueError(f"Gate mismatch: {key}")
    if not expected["G0"]["pass"]:
        raise ValueError("G0 failed")
    return {"G1": {f: r["pass"] for f, r in expected["G1"].items()},
            "G3a": expected["G3a"]["pass"],
            "G3b": {f: r["pass"] for f, r in expected["G3b"].items()}}


def volume_review(md, pair):
    """Review volume after the trading day. It must never determine an opening trade."""
    volume = md.panel.wide("volume")
    count = missing = 0
    events = set()
    for run in pair:
        fills = pd.read_parquet(run["dir"] / "fills.parquet")
        orders = fills[fills.method.isin(INVESTABLE) & fills.side.ne("exit") & (fills.notional.abs() > 1e-10)]
        for date, group in orders.groupby("date"):
            traded = volume.loc[date].reindex(group.id)
            count += int(traded.eq(0).sum())
            missing += int(traded.isna().sum())
            events.update((str(date.date()), str(i)) for i in traded.index[traded.eq(0)])
    return {"zero_fills": count, "missing": missing, "events": sorted(events)}


def replay(md, cfg, frame, pair):
    """Replay fixed targets at base costs. Only change execution, never refit or select a method."""
    records = []
    for period, run in zip(("train", "validation"), pair, strict=True):
        d = run["dir"]
        sub = frame[frame.period == period]
        targets = pd.read_parquet(d / "targets.parquet")
        core = dict(ts=list(sub.decision), t_end=sub.holding.iloc[-1], targets=targets)
        port = build_portfolios(md, core, INVESTABLE)
        daily = pd.read_parquet(d / "portfolio_nav.parquet")
        daily = daily[(daily.cost_bps == cfg.costs_bps.base) & (daily.haircut == "base")]
        # Suspended holdings retain the last mark. Do not use a future missing series as evidence of a sale.
        without_exits = replace(port.inp, exit_idx=np.full_like(port.inp.exit_idx, -1))
        for method in INVESTABLE:
            old = daily[daily.method == method].sort_values("date").set_index("date")
            if not old.index.equals(port.inp.dates):
                raise ValueError(f"Incomplete daily NAV for {period} {method}")
            for mode in ("original", "retry", "retry_no_inferred_exit"):
                inp = without_exits if mode == "retry_no_inferred_exit" else port.inp
                result = simulate(inp, port.reb[method], cfg.costs_bps.base, cfg.data.delist_haircut.base,
                                  cfg.gates.accounting_tol, retry_unfunded=mode != "original")
                values = result.nav.to_numpy()
                if not np.isfinite(values).all() or not np.isfinite(result.cash).all():
                    raise ValueError("Non-finite accounting")
                delta = np.abs(values - old.nav.to_numpy())
                cash_delta = np.abs(result.cash.to_numpy() - old.cash.to_numpy())
                if mode == "original" and max(delta.max(), cash_delta.max()) > cfg.gates.accounting_tol:
                    raise ValueError(f"Cannot reproduce saved NAV or cash for {period} {method}")
                records.append(dict(period=period, method=method, mode=mode, days=len(old),
                                    max_nav_difference=float(delta.max()), max_cash_difference=float(cash_delta.max()),
                                    exit_count=int(result.fills.side.eq("exit").sum())))
    return pd.DataFrame(records)


@contextmanager
def app_environment():
    # Restoring the whole Windows environment can remove empty Git configuration values.
    env = {"FACTOR_LAB_APP_SOURCE": "real", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
           "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}
    old = {k: os.environ.get(k) for k in env}
    try:
        os.environ.update(env)
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def app_smoke(paths):
    from streamlit.testing.v1 import AppTest

    if (paths.holdout_report / "summary.md").exists():
        raise ValueError("Review the development results separately from an existing holdout report")
    with app_environment():
        at = AppTest.from_file(str(paths.repo / "app.py"), default_timeout=120).run()
    if at.exception or at.error or not at.tabs or not at.dataframe:
        raise ValueError("Dashboard did not render its result tables")
    return {"tabs": len(at.tabs), "tables": len(at.dataframe)}


def check(paths, out):
    cfg = load_config(paths.config)
    if paths.fixture:
        raise ValueError("Use season_readiness --fixture for the short synthetic calendar")
    before = sha256_file(paths.ledger)
    build = verify_build(paths, cfg)
    md = load_dev_data(cfg, paths)
    frame = observations(md, cfg)
    checked = check_pair(paths, cfg, frame)
    pair = latest_pair(paths)
    if [r["run_id"] for r in pair] != [checked[k]["run_id"] for k in ("train", "validation")]:
        raise ValueError("Dashboard and verified baseline pair differ")
    for run in pair:
        outputs = json.loads((run["dir"] / "run_manifest.json").read_text(encoding="utf8"))["outputs"]
        if not {"portfolio_nav.parquet", "targets.parquet", "fills.parquet"}.issubset(outputs):
            raise ValueError("Missing replay inputs")
    gates = audit_gates(cfg, pair)
    overview = summarize(frame, cfg)
    print("Baseline pair checked. Replaying daily balances...", flush=True)
    playback = replay(md, cfg, frame, pair)
    volume = volume_review(md, pair)
    print("Checking complete calendar years...", flush=True)
    monthly = monthly_observations(md, cfg, frame)
    forecasts = walk_forward(monthly, cfg.holdout_start, cfg.period_bounds("validation")[0])
    annual = annual_table(forecasts)
    compare = comparison(forecasts)
    if not annual.observed.eq(12).all():
        raise ValueError("Not all holding months have a usable IC")
    portfolios, detail = evaluate(md, cfg, monthly)
    if (len(portfolios) != len(INVESTABLE) * annual.year.nunique()
            or set(portfolios.year) != set(annual.year) or not portfolios.test_months.eq(12).all()
            or len(detail) != 12 * len(portfolios) or detail.duplicated(["method", "holding"]).any()):
        raise ValueError("Incomplete annual portfolio tests")
    print("Rendering the dashboard offline...", flush=True)
    ui = app_smoke(paths)
    if verify_build(paths, cfg) != build or before != sha256_file(paths.ledger):
        raise ValueError("Inputs or trials changed during the check")
    from src.engine import check_built
    check_built(cfg, paths)
    if check_pair(paths, cfg, frame) != checked:
        raise ValueError("Baseline pair changed during the check")
    summary = dict(time=datetime.now().astimezone().isoformat(timespec="minutes"), build=build, runs=checked,
                   config_hash=config_hash(cfg), cost_bps=cfg.costs_bps.base,
                   app=ui, gates=gates, periods=overview, ledger_unchanged=True, viewing_ready=True,
                   coverage_min=cfg.mining.min_coverage, min_months=cfg.gates.state_min_months, volume=volume,
                   research_blocked=(overview["train"]["g5_coverage_blocked"]
                                     or any(s["g3a_sample_blocked"] for s in overview.values())
                                     or not gates["G3a"] or not any(gates["G1"].values())
                                     or not any(gates["G3b"].values())),
                   annual_folds=int(annual.year.nunique()), days_checked=int(playback[playback["mode"] == "original"].days.sum()),
                   max_nav_delta=float(playback.max_nav_difference.max()),
                   max_cash_delta=float(playback.max_cash_difference.max()))
    out.mkdir(exist_ok=True, parents=True)
    verify_rollup(portfolios, detail)
    summary["ai"], model = audit(paths, cfg, md, frame, monthly, pair, summary)
    if before != sha256_file(paths.ledger):
        raise ValueError("Ledger changed during AI review")
    summary["hashes"] = {}
    model.to_csv(out / "ai_months.csv", index=False, encoding="utf-8-sig")
    summary["hashes"]["ai_months"] = sha256_file(out / "ai_months.csv")
    for name, data in (("portfolio_folds", portfolios), ("portfolio_months", detail), ("monthly", monthly), ("walk_forward", forecasts), ("annual", annual),
                       ("comparison", compare), ("execution", playback)):
        data.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        summary["hashes"][name] = sha256_file(out / f"{name}.csv")
    return summary, compare, annual


def main():
    from tools.review_page import render

    parser = argparse.ArgumentParser(description=__doc__)
    paths = get_paths(False)
    parser.add_argument("--out", type=Path, default=paths.reports / "lab_check")
    parser.add_argument("--strict", action="store_true", help="Exit 2 for unresolved evidence or manual review")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    status, page = out / "status.json", out / "index.html"
    status.write_text('{"viewing_ready":false,"state":"checking"}', encoding="utf8")
    page.write_text('<meta charset="utf-8">กำลังตรวจ กรุณารอผลรอบนี้', encoding="utf8")
    try:
        summary, compare, annual = check(paths, out)
        html = render(summary, compare, annual)
        status.write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf8")
        (out / "status.sha256").write_text(sha256_file(status), encoding="ascii")
        if out.resolve() == (paths.reports / "lab_check").resolve():
            from streamlit.testing.v1 import AppTest
            with app_environment():
                at = AppTest.from_file(str(paths.repo / "app.py"), default_timeout=120)
                at.session_state["view"] = "Walk-Forward"
                at.run()
                if (at.exception or at.error or not at.dataframe
                        or len(at.dataframe[0].value) != summary["annual_folds"]
                        or "ปีทดสอบ" not in at.dataframe[0].value):
                    raise ValueError("Walk-Forward view did not render verified portfolio years")
                at.radio(key="view").set_value("AI").run()
                if at.exception or at.error or not at.dataframe or not any("AI" in h.value for h in at.header):
                    raise ValueError("AI readiness view unavailable")
        page.write_text(html, encoding="utf8")
    except Exception as exc:
        from html import escape
        message = f"{type(exc).__name__}: {exc}"
        status.write_text(json.dumps(dict(viewing_ready=False, error=message)), encoding="utf8")
        page.write_text('<meta charset="utf-8"><h1>ตรวจไม่ผ่าน</h1><p>ยังยืนยันผลปัจจุบันไม่ได้</p><pre>'
                        + escape(message) + '</pre><p>ตรวจไฟล์ที่ระบุและการเปลี่ยนแปลงชุดข้อมูลก่อนรันใหม่</p>',
                        encoding="utf8")
        print(f"CHECK FAILED: {message}", file=sys.stderr)
        return 1
    print(f"VIEW READY | {summary['annual_folds']} annual tests | research blocked: {summary['research_blocked']}")
    print(f"AI REVIEW | {summary['ai']['verdict']} | anomalies: {summary['ai']['flagged']} | "
          f"E6: {summary['ai']['e6']['state']} | blockers: {summary['ai']['blockers']}")
    print(page)
    return 2 if args.strict and summary["ai"]["verdict"] != "checks_passed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
