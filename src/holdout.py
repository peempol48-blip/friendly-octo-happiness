"""The sealed holdout (CLAUDE.md §13.1). Human only: `run_lab.py holdout --plan holdout_plan.md`.

Refuses unless ALL hold: the plan front matter is complete and approved_by_human is true; tag
`holdout-ready` is at HEAD; the working tree is clean; every config's sha256 matches the plan; the
snapshot id matches; the sealed holdout panel's sha256 matches the build manifest; holdout/.lock is
absent; stdin is a TTY and the human types the first 8 hex characters of the plan's sha256.
The lock is written as soon as the guards pass (the holdout counts as opened from then on).
Results are reported whatever they are.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from src.config import load_config
from src.manifest import sha256_file, utc_now, write_json

REQUIRED = ("snapshot_id", "holdout_end", "configs", "expected_direction", "success_criterion", "approved_by_human")
TAG = "holdout-ready"


class HoldoutRefused(Exception):
    pass


def _stdin_is_tty() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def _ask(prompt: str) -> str:
    return input(prompt)


def parse_plan(path) -> tuple[dict, str]:
    path = Path(path)
    if not path.exists():
        raise HoldoutRefused(f"plan {path} not found")
    raw = path.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if not text.startswith("---\n") or "\n---" not in text[4:]:
        raise HoldoutRefused("plan needs YAML front matter between --- lines")
    front = yaml.safe_load(text[4:text.index("\n---", 4)]) or {}
    missing = [k for k in REQUIRED if k not in front]
    if missing:
        raise HoldoutRefused(f"plan front matter is missing {missing}")
    cfgs = front["configs"]
    if not isinstance(cfgs, list) or not 1 <= len(cfgs) <= 2 or not all("path" in c and "sha256" in c for c in cfgs):
        raise HoldoutRefused("configs must list the baseline plus at most 1 variant, each with path and sha256")
    front["holdout_end"] = str(front["holdout_end"])
    return front, hashlib.sha256(raw).hexdigest()


def _git(repo, *args) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        return ""
    return r.stdout.strip()


def check_guards(plan_path, repo, paths) -> tuple[dict, str]:
    front, sha = parse_plan(plan_path)
    if front.get("approved_by_human") is not True:
        raise HoldoutRefused("approved_by_human is not true in the plan")
    head = _git(repo, "rev-parse", "HEAD")
    tag = _git(repo, "rev-parse", "-q", "--verify", f"refs/tags/{TAG}^{{commit}}")
    if not head or tag != head:
        raise HoldoutRefused(f"tag {TAG} is not at HEAD")
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise HoldoutRefused("the working tree is not clean (commit or revert tracked changes)")
    for c in front["configs"]:
        p = Path(repo) / c["path"]
        if not p.exists():
            raise HoldoutRefused(f"config {c['path']} not found")
        if sha256_file(p) != str(c["sha256"]):
            raise HoldoutRefused(f"sha256 mismatch for {c['path']}")
    cfg = load_config(Path(repo) / front["configs"][0]["path"])
    if str(cfg.data.snapshot_id) != str(front["snapshot_id"]):
        raise HoldoutRefused(f"snapshot_id in plan ({front['snapshot_id']}) differs from config ({cfg.data.snapshot_id})")
    bm_path = paths.processed / "build_manifest.json"
    if not bm_path.exists() or not paths.holdout_panel.exists():
        raise HoldoutRefused("no build manifest or sealed holdout panel; run `build` first")
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    if sha256_file(paths.holdout_panel) != bm["holdout"]["sha256"]:
        raise HoldoutRefused("sha256 of the sealed holdout panel differs from the build manifest")
    if bm.get("snapshot_data_end") and front["holdout_end"] > bm["snapshot_data_end"]:
        raise HoldoutRefused(f"holdout_end {front['holdout_end']} is after the snapshot end {bm['snapshot_data_end']}")
    if paths.holdout_lock.exists():
        raise HoldoutRefused("holdout/.lock exists: the holdout was already opened once")
    if not _stdin_is_tty():
        raise HoldoutRefused("stdin is not a TTY: the holdout must be opened by a human at a terminal")
    code = _ask(f"Plan sha256 is {sha}.\nType its first 8 hex characters to open the holdout once: ")
    if code.strip().lower() != sha[:8]:
        raise HoldoutRefused("confirmation code does not match the plan's sha256")
    return front, sha


def load_holdout_data(cfg, paths, holdout_end):
    """Dev + sealed holdout panel up to holdout_end, with a universe and price status for those dates."""
    from src.data.build_panel import (
        MARKET_IDS,
        load_ticker_map,
        make_calendar,
        members_at,
        membership_rows,
        price_status,
    )
    from src.data.fetch import parse_constituents
    from src.engine import MarketData
    from src.pit import Panel

    end = pd.Timestamp(holdout_end)
    dev = pd.read_parquet(paths.processed / "panel_dev.parquet")
    hold = pd.read_parquet(paths.holdout_panel)
    long = pd.concat([dev, hold], ignore_index=True)
    full_days = pd.DatetimeIndex(sorted(long.loc[long["id"] == "^GSPC", "date"].unique()))
    cal = make_calendar(full_days)
    long = long[long["date"] <= end]
    panel = Panel.from_long(long, holdout_start=cfg.holdout_start, allow_holdout=True)
    days = full_days[full_days <= end]
    stocks = long[~long["id"].isin(MARKET_IDS)]
    adj = stocks.pivot(index="date", columns="id", values="adj_close").reindex(days)
    status = price_status(adj, days, end, cfg.data.end_of_data_pending_days)

    dev_uni = pd.read_parquet(paths.processed / "universe.parquet")
    raw = paths.snapshot_dir(cfg.data.snapshot_id) / "raw"
    fixture = cfg.data.constituents_repo == "fixture"
    cons = parse_constituents(pd.read_csv(raw / "constituents.csv"), start=cfg.universe.start,
                              min_n=60 if fixture else 480, max_n=80 if fixture else 510)
    rows = membership_rows(cons, cfg.universe.start, load_ticker_map(paths.data / "ticker_map.csv"))
    me = cal.loc[cal["is_month_end"] & (cal["date"] >= cfg.holdout_start) & (cal["date"] <= end), "date"]
    recs = []
    for t in me:
        for i, rawtk in members_at(rows, t).items():
            priced = bool(i in adj.columns and pd.notna(adj.at[t, i]))
            recs.append({"date": t, "id": i, "raw_ticker": rawtk, "priced": priced,
                         "missing_reason": "" if priced else "no_price"})
    uni = pd.concat([dev_uni, pd.DataFrame(recs, columns=dev_uni.columns)], ignore_index=True)
    return MarketData(panel=panel, universe=uni, status=status, days=days, allow_holdout=True)


def run_holdout_command(plan_path, repo, paths, log=print) -> Path:
    from src.engine import run_backtest

    front, sha = check_guards(plan_path, repo, paths)
    paths.holdout_dir.mkdir(parents=True, exist_ok=True)
    paths.holdout_lock.write_text(json.dumps({"opened_utc": utc_now(), "plan_sha256": sha}) + "\n", encoding="utf-8")
    out = paths.holdout_report
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout_plan.md").write_bytes(Path(plan_path).read_bytes())
    summary = ["# Holdout report\n", f"- Plan sha256: `{sha}`", f"- Opened (UTC): {utc_now()}",
               f"- Holdout end: {front['holdout_end']}", f"- Expected direction: {front['expected_direction']}",
               f"- Success criterion: {front['success_criterion']}",
               "- Results are reported whatever they are.\n"]
    quarterly = []
    for k, c in enumerate(front["configs"]):
        label = "baseline" if k == 0 else "variant"
        cfg = load_config(Path(repo) / c["path"])
        md = load_holdout_data(cfg, paths, front["holdout_end"])
        res = run_backtest(cfg, paths, "holdout", md=md, data_end=front["holdout_end"],
                           experiment=c.get("experiment"), status_ok="holdout",
                           notes=f"holdout plan {sha[:8]} ({label})", log=log)
        m = res.metrics
        (out / f"metrics_{label}.json").write_bytes((res.run_dir / "metrics.json").read_bytes())
        summary.append(f"## {label}: run `{res.run_id}` ({c['path']}"
                       + (f", experiment {c['experiment']}" if c.get("experiment") else "") + ")\n")
        summary.append(f"G0: {'PASS' if m['g0']['pass'] else 'FAIL'}; months: {m['n_months']}\n")
        summary.append("| method | net Sharpe (ann.) | net CAGR | max drawdown | turnover / rebalance |")
        summary.append("|---|---|---|---|---|")
        for name, v in m["methods"].items():
            summary.append(f"| {name} | {v['net']['sharpe_ann']:.3f} | {v['net']['cagr']:.4f} | "
                           f"{v['net']['max_dd']:.4f} | {v['turnover_per_rebalance']:.3f} |")
        for f in ("mom", "lv"):
            ic = m["factors"][f]["ic"]
            summary.append(f"\n{f}: mean IC {ic['mean']:.4f} (NW t {ic['nw_t']:.2f}); "
                           f"Q5-Q1 {m['factors'][f]['q5_q1']['mean']:.4f}")
        summary.append("")
        for name, v in m["methods"].items():
            for q, r in v["quarterly"].items():
                quarterly.append({"config": label, "method": name, "quarter": q, "net_return": r})
    with (out / "quarterly_returns.csv").open("w", encoding="utf-8", newline="") as fh:
        pd.DataFrame(quarterly).to_csv(fh, index=False, lineterminator="\n", float_format="%.8g")
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8", newline="\n")
    write_json(out / "report_manifest.json", {"plan_sha256": sha, "configs": front["configs"],
                                              "created_utc": utc_now()})
    return out
