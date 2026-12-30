"""Read-only diagnostics on frozen development targets. No new selection, trials or holdout access."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.survivorship import exit_table
from src.engine import build_portfolios, load_dev_data
from src.eval.walkforward import load_table, verified_result, wf_dir
from src.execution import simulate
from src.manifest import sha256_file
from src.paths import get_paths
from src.runs import latest_pair
from tools.leader_audit import leader_path


def input_paths(paths, tr, va):
    files = [
        paths.config,
        paths.ledger,
        wf_dir(paths, tr, va) / "result.json",
        paths.repo / "tools/event_replay.py",
        paths.repo / "tools/leader_audit.py",
        paths.repo / "src/execution.py",
        paths.repo / "src/engine.py",
    ]
    files += [
        paths.processed / n
        for n in ("panel_dev.parquet", "price_status.parquet", "universe.parquet", "calendar.parquet")
    ]
    for run in [tr, va]:
        files.extend(
            Path(run["dir"]) / n
            for n in (
                "run_manifest.json",
                "targets.parquet",
                "monthly_returns.parquet",
                "market_state.parquet",
            )
        )
    return files


def missing_prices(md, cfg):
    events = exit_table(md.universe, cfg.dev_end)
    lost = events[~events.priced_at_exit].merge(
        md.universe, left_on=["id", "last_member_date"], right_on=["id", "date"], how="left", validate="1:1"
    )
    if lost.missing_reason.isna().any():
        raise ValueError("Unclassified missing prices")
    lost["next_check"] = lost.missing_reason.map(
        {
            "no_yahoo_data": "source_historical_prices_and_terminal_value",
            "ticker_reuse": "resolve_historical_security_id",
            "override_excluded": "verify_original_exclusion",
        }
    ).fillna("review")
    return len(events), lost[["last_member_date", "id", "raw_ticker", "missing_reason", "next_check"]]


def schedule(dates, chosen, reb, index):
    years = sorted(map(int, chosen))
    months = dates[dates.year.isin(years)]
    if not years or not months.to_period("M").equals(
        pd.period_range(f"{years[0]}-01", f"{years[-1]}-12", freq="M")
    ):
        raise ValueError("Incomplete decision calendar")
    prior = dates[dates < months[0]]
    if not len(prior) or prior[-1].to_period("M") + 1 != months[0].to_period("M"):
        raise ValueError("Missing first decision")
    decisions = pd.DatetimeIndex([prior[-1], *months[:-1]])
    plans = {name: {} for name in ["selection", "static"]}
    for decision, holding in zip(decisions, months, strict=True):
        i = index.get_loc(decision)
        plans["selection"][i] = reb[chosen[str(holding.year)]][i]
        plans["static"][i] = reb["static"][i]
    return decisions, months, plans


def replay(paths, out):
    cfg = load_config(paths.config)
    tr, va = latest_pair(paths)
    chosen = verified_result(cfg, paths, tr, va)["chosen"]
    dates = load_table(cfg, tr, va).index
    if dates.max() >= cfg.holdout_start or list(sorted(map(int, chosen))) != list(range(2006, 2019)):
        raise ValueError("Development window only")
    inputs = input_paths(paths, tr, va)
    before = [sha256_file(f) for f in inputs]
    md = load_dev_data(cfg, paths)
    count, lost = missing_prices(md, cfg)
    states = []
    targets = []
    for run in (tr, va):
        root = Path(run["dir"])
        meta = json.loads((root / "run_manifest.json").read_text(encoding="utf8"))
        if meta["outputs"].get("targets.parquet") != sha256_file(root / "targets.parquet"):
            raise ValueError("Unverified weights")
        if meta["outputs"].get("market_state.parquet") != sha256_file(root / "market_state.parquet"):
            raise ValueError("Unverified market regime")
        states.append(pd.read_parquet(root / "market_state.parquet").set_index("date").trend)
        targets.append(pd.read_parquet(root / "targets.parquet"))
    first = dates[dates.year < 2006][-1]
    ts = dates[(dates >= first) & (dates < dates[-1])]
    target = pd.concat(targets, ignore_index=True)
    target = target[target.date.isin(ts)]
    methods = sorted(set(chosen.values()) | {"static"})
    sums = target.groupby(["date", "method"]).weight.sum().reindex(pd.MultiIndex.from_product([ts, methods]))
    if not np.allclose(sums, 1) or target.weight.lt(0).any():
        raise ValueError("Missing or invalid frozen portfolio weights")
    port = build_portfolios(md, {"targets": target, "ts": list(ts), "t_end": dates[-1]}, methods)
    decisions, months, plans = schedule(dates, chosen, port.reb, port.inp.dates)
    volume = md.panel.wide("volume").reindex(index=port.inp.dates, columns=port.ids)
    # This sensitivity keeps unverified terminations frozen. No hindsight liquidation proceeds.
    source = replace(port.inp, exit_idx=np.full_like(port.inp.exit_idx, -1))
    trend = pd.concat(states).sort_index().reindex(ts)
    if trend.isna().any():
        raise ValueError("Missing decision regime")
    regime = trend.reindex(source.dates).ffill().shift(1).to_numpy()
    detail = []
    flagged = []
    for book, plan in plans.items():
        r = simulate(
            source,
            plan,
            cfg.costs_bps.base,
            cfg.data.delist_haircut.base,
            cfg.gates.accounting_tol,
            retry_unfunded=True,
        )
        if not np.isfinite(r.nav).all() or r.nav.min() <= 0:
            raise ValueError("Invalid NAV")
        if book == "selection":
            daily = leader_path(source, r, regime)
        missing = ((r.shares.abs().to_numpy() > 1e-10) & ~np.isfinite(source.adj_close)).sum(axis=1)
        for f in r.fills.itertuples():
            v = volume.at[f.date, f.id]
            if abs(f.notional) > 1e-10 and (not np.isfinite(v) or v <= 0):
                flagged.append({"date": str(f.date.date()), "id": f.id, "side": f.side, "book": book})
        costs = r.fills.groupby(r.fills.date.dt.to_period("M")).cost.sum()
        for d, t in zip(decisions, months, strict=True):
            detail.append(
                {
                    "book": book,
                    "month": str(t.date()),
                    "method": chosen[str(t.year)] if book == "selection" else "static",
                    "return_net": r.nav.at[t] / r.nav.at[d] - 1,
                    "nav": r.nav.at[t],
                    "cash": r.cash.at[t],
                    "fees": costs.get(t.to_period("M"), 0.0),
                    "unpriced_position_days": int(missing[(source.dates > d) & (source.dates <= t)].sum()),
                }
            )
    frame = pd.DataFrame(detail)
    series = frame.pivot(index="month", columns="book", values="return_net")
    diff = series.selection - series.static
    if len(diff) != 156 or not np.isfinite(diff).all() or before != [sha256_file(f) for f in inputs]:
        raise ValueError("Stale inputs or invalid results")
    out.mkdir(exist_ok=True, parents=True)
    lost.to_csv(out / "missing_exits.csv", index=False, encoding="utf-8-sig")
    frame.to_csv(out / "continuous.csv", index=False)
    daily.to_csv(out / "leader_days.csv", index=False)
    summary = {
        "inputs": before,
        "pair": [tr["run_id"], va["run_id"]],
        "months": len(diff),
        "mean_delta": float(diff.mean()),
        "exits": count,
        "reasons": lost.missing_reason.value_counts().to_dict(),
        "volume_flags": flagged,
        "stale_marks": int(frame.unpriced_position_days.sum()),
        "files": {
            f: sha256_file(out / f) for f in ("continuous.csv", "missing_exits.csv", "leader_days.csv")
        },
    }
    path = out / "replay.json"
    path.write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf8")
    (out / "replay.sha256").write_text(sha256_file(path), encoding="ascii")
    print({k: v for k, v in summary.items() if k not in ("inputs", "files")})


if __name__ == "__main__":
    p = get_paths(False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=p.reports / "event_replay")
    replay(p, parser.parse_args().out)
