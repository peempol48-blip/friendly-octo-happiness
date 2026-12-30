"""Post-hoc sensitivity only. Omit suspect opens to bound the impact of flagged fills.
Never use final daily volume for the base portfolio or change its original targets.
"""

import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.app_events import load_replay
from src.config import load_config
from src.engine import build_portfolios, load_dev_data
from src.eval.walkforward import load_table, verified_result
from src.execution import simulate
from src.manifest import sha256_file
from src.paths import get_paths
from src.runs import latest_pair
from tools.event_replay import schedule


def check(paths):
    summary, continuous, _ = load_replay(paths)
    original = pd.read_csv(BytesIO(continuous)).pivot(index="month", columns="book", values="return_net")
    cfg = load_config(paths.config)
    pair = latest_pair(paths)
    chosen = verified_result(cfg, paths, *pair)["chosen"]
    calendar = load_table(cfg, *pair).index
    if calendar.max() >= cfg.holdout_start:
        raise ValueError("Development only")
    ts = calendar[
        (calendar >= calendar[calendar.year < min(map(int, chosen))][-1]) & (calendar < calendar[-1])
    ]
    weights = pd.concat([pd.read_parquet(Path(r["dir"]) / "targets.parquet") for r in pair])
    data = load_dev_data(cfg, paths)
    port = build_portfolios(
        data,
        {"targets": weights[weights.date.isin(ts)], "ts": list(ts), "t_end": calendar[-1]},
        sorted(set(chosen.values()) | {"static"}),
    )
    decisions, months, plans = schedule(calendar, chosen, port.reb, port.inp.dates)
    src = replace(port.inp, exit_idx=np.full_like(port.inp.exit_idx, -1))
    flags = sorted({(pd.Timestamp(f["date"]), f["id"]) for f in summary["volume_flags"]})
    if not flags:
        return {"state": "no_flags"}
    changed = src.adj_open.copy()
    for date, sid in flags:
        changed[src.dates.get_loc(date), src.ids.index(sid)] = np.nan
    alt = {}
    fills = []
    for name, plan in plans.items():
        for mode, inp in [("original", src), ("blocked", replace(src, adj_open=changed))]:
            p = simulate(
                inp,
                plan,
                cfg.costs_bps.base,
                cfg.data.delist_haircut.base,
                cfg.gates.accounting_tol,
                retry_unfunded=True,
            )
            r = p.nav.loc[months].values / p.nav.loc[decisions].values - 1
            if mode == "original":
                if not np.allclose(r, original[name], rtol=0, atol=1e-12):
                    raise ValueError("Frozen book changed")
                continue
            alt[name] = r
            for date, sid in flags:
                later = p.fills[(p.fills.date >= date) & (p.fills.id == sid)]
                if later.date.eq(date).any():
                    raise ValueError("Executed on blocked open")
                fills.append(
                    {
                        "book": name,
                        "id": sid,
                        "blocked": str(date.date()),
                        "next_fill": str(later.date.iloc[0].date()) if len(later) else None,
                    }
                )
    difference = alt["selection"] - alt["static"]
    return {
        "state": "EXPLORATORY_ONLY",
        "baseline_mean": summary["mean_delta"],
        "blocked_mean": float(difference.mean()),
        "fills": fills,
        "months_changed": int(
            (np.abs(difference - (original.selection - original.static).to_numpy()) > 1e-12).sum()
        ),
    }


if __name__ == "__main__":
    paths = get_paths(False)
    root = paths.reports / "event_replay"
    digest = sha256_file(root / "replay.json")
    result = check(paths)
    if sha256_file(root / "replay.json") != digest:
        raise ValueError("Replay changed during audit")
    result["source"] = digest
    (root / "opening_sensitivity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    print(result)
