"""Files the month-by-month trace in the app needs: w_mom.parquet and stock_returns.parquet.

Every new backtest writes both. `backfill_trace_files` recreates them for runs made before they existed, with the
engine's own functions (method_weights, forward_returns) and the run's own config, so the result is identical to
what the engine would have written. Reading run files and the dev panel only: never a new trial.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.config import WeightsCfg
from src.eval.univariate import forward_returns
from src.weights import method_weights


def w_mom_long(w: pd.DataFrame) -> pd.DataFrame:
    """Engine's date x method frame -> long (date, method, w_mom)."""
    out = w.copy()
    out.index = pd.DatetimeIndex(out.index, name="date")
    out = out.reset_index().melt(id_vars="date", var_name="method", value_name="w_mom")
    return out.sort_values(["date", "method"]).reset_index(drop=True)


def stock_returns_long(rows: list[pd.DataFrame]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["date", "id", "fwd_ret"])
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["date", "id"]).reset_index(drop=True)


def _run_cfg(run_dir: Path) -> dict:
    return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["config"]


def backfill_trace_files(run_dir, md) -> list[Path]:
    """Write whichever of the two files is missing; returns the paths written.
    md must be the data the run was made on; without it (None) stock_returns.parquet is left out."""
    d = Path(run_dir)
    todo = [n for n in ("w_mom.parquet", "stock_returns.parquet") if not (d / n).exists()]
    if not todo:
        return []
    rc = _run_cfg(d)
    scores = pd.read_parquet(d / "scores.parquet")
    states = pd.read_parquet(d / "market_state.parquet").set_index("date")["state"]
    ts = list(states.index)
    wrote = []
    if "w_mom.parquet" in todo:
        fs = pd.read_parquet(d / "factor_strength.parquet")
        rs63 = (fs.set_index("date") if "date" in fs.columns else fs)["rs63"].reindex(states.index)
        min_n = rc["universe"]["min_eligible"]
        g = scores[scores["date"].isin(ts)].groupby("date")
        skipped = pd.DataFrame({"mom": g["mom_eligible"].sum() < min_n, "lv": g["lv_eligible"].sum() < min_n})
        cfg = SimpleNamespace(weights_mom=WeightsCfg.model_validate(rc["weights_mom"]))
        w = method_weights(states, rs63, skipped.reindex(states.index), cfg)
        w_mom_long(w).to_parquet(d / "w_mom.parquet", index=False)
        wrote.append(d / "w_mom.parquet")
    if "stock_returns.parquet" in todo and md is not None:
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        t_end = pd.Timestamp(metrics["period_end"])
        haircut = rc["data"]["delist_haircut"]["base"]
        by_date = {t: s for t, s in scores.groupby("date")}
        rows = []
        for k, t in enumerate(ts):
            t_next = ts[k + 1] if k + 1 < len(ts) else t_end
            gt = by_date[t]
            ids = gt.loc[gt["mom_eligible"] | gt["lv_eligible"], "id"].tolist()
            fwd = forward_returns(md.panel, ids, t, t_next, t_end, md.status, haircut, allow_holdout=md.allow_holdout)
            rows.append(pd.DataFrame({"date": t, "id": fwd.index, "fwd_ret": fwd.to_numpy(float)}))
        stock_returns_long(rows).to_parquet(d / "stock_returns.parquet", index=False)
        wrote.append(d / "stock_returns.parquet")
    return wrote
