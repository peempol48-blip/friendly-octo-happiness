"""E7.1 survivorship diagnostics (prereg Addendum E7.1): reporting only, development dates only.

The free price source has no history for most companies that left the index, so the priced universe is
tilted toward survivors and a long-short Q5-Q1 is biased against Momentum and Low Vol. This module measures
how much of the exits the data covers; it never changes a gate.
"""

from __future__ import annotations

import pandas as pd

from src.manifest import write_json

LABEL_TH = "ทดสอบไม่ได้บนข้อมูลนี้: ขาดราคาของหุ้นที่ออกจากดัชนี ความเอียงสวนทางกับ Q5−Q1"
LABEL_EN = ("not testable on this data: prices of names that left the index are missing; "
            "the bias runs against Q5-Q1")


def exit_table(universe: pd.DataFrame, dev_end) -> pd.DataFrame:
    """One row per exit: a member at a universe month-end that is not a member at the next one (<= dev_end)."""
    u = universe.copy()
    u["date"] = pd.to_datetime(u["date"])
    u = u[u["date"] <= pd.Timestamp(dev_end)]
    dates = sorted(u["date"].unique())
    members = {d: g for d, g in u.groupby("date")}
    rows = []
    for a, b in zip(dates[:-1], dates[1:], strict=True):
        nxt = set(members[b]["id"])
        gone = members[a][~members[a]["id"].isin(nxt)]
        rows += [(i, pd.Timestamp(a), bool(p)) for i, p in zip(gone["id"], gone["priced"], strict=True)]
    out = pd.DataFrame(rows, columns=["id", "last_member_date", "priced_at_exit"])
    return out.sort_values(["last_member_date", "id"]).reset_index(drop=True)


def _coverage(t: pd.DataFrame) -> dict:
    n = int(len(t))
    k = int(t["priced_at_exit"].sum()) if n else 0
    return {"exits": n, "exits_priced": k, "exit_coverage": (k / n) if n else None}


def pair_stats(train: dict | None, validation: dict | None) -> dict:
    """From the baseline pair's metrics: yearly return gap between the equal-weight universe and SPY, and
    whether the stress haircut changes any method's net Sharpe (it cannot when no held name ever exits)."""
    if not train or not validation:
        return {"ew_minus_spy_cagr": None, "stress_equals_base": None}
    gap, same = {}, True
    for name, m in (("train", train), ("validation", validation)):
        ew = m["benchmarks"]["ew"]["gross"].get("cagr")
        spy = (m["benchmarks"].get("spy") or {}).get("cagr")
        gap[name] = (float(ew) - float(spy)) if ew is not None and spy is not None else None
        for v in m["methods"].values():
            same = same and v["stress_haircut"]["net_sharpe_m"] == v["net"]["sharpe_m"]
    return {"ew_minus_spy_cagr": gap, "stress_equals_base": bool(same)}


def build_survivorship(cfg, paths) -> dict:
    """Write reports/survivorship.json from the dev universe, the price status and the latest baseline pair."""
    from src.runs import RunLookupError, latest_pair, load_metrics

    u = pd.read_parquet(paths.processed / "universe.parquet")
    u["date"] = pd.to_datetime(u["date"])
    u = u[u["date"] <= cfg.dev_end]
    t = exit_table(u, cfg.dev_end)
    by_period = {}
    for name in ("train", "validation"):
        lo, hi = cfg.period_bounds(name)
        by_period[name] = _coverage(t[(t["last_member_date"] >= lo) & (t["last_member_date"] <= hi)])
    st = pd.read_parquet(paths.processed / "price_status.parquet")
    try:
        tr, va = latest_pair(paths)
        pair = pair_stats(load_metrics(tr["dir"]), load_metrics(va["dir"]))
        pair["pair"] = {"train_run_id": tr["run_id"], "validation_run_id": va["run_id"]}
    except RunLookupError:
        pair = {**pair_stats(None, None), "pair": None}
    cov = _coverage(t)
    summary = {
        "last_date": str(u["date"].max().date()) if len(u) else None,
        **cov,
        "exit_coverage_min": float(cfg.research.exit_coverage_min),
        "survivor_only": bool(cov["exit_coverage"] is not None
                              and cov["exit_coverage"] < cfg.research.exit_coverage_min),
        "terminated": int((st["status"] == "terminated").sum()),
        "priced_names": int(len(st)),
        "by_period": by_period,
        **pair,
        "label": LABEL_EN,
        "note": "reporting only (prereg Addendum E7.1); no gate uses these numbers",
    }
    paths.reports.mkdir(parents=True, exist_ok=True)
    write_json(paths.reports / "survivorship.json", summary)
    return summary


def gate_labels(summary: dict | None) -> dict:
    """Text to show beside the results of G1 and G5 (None = no label)."""
    flagged = bool(summary and summary.get("survivor_only"))
    return {"G1": LABEL_TH if flagged else None, "G5": LABEL_TH if flagged else None}
