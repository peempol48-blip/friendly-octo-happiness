"""Append-only trial ledger (CLAUDE.md §14). Rows are never edited or deleted."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd

LEDGER_COLUMNS = [
    "run_id", "created_utc", "git_commit", "config_hash", "snapshot_id",
    "period", "actor",
    "experiment_type", "params_json", "parent_run_id",
    "method", "cost_bps", "haircut",
    "net_sharpe_m", "gross_sharpe_m", "n_months",
    "g0_pass", "status",
    "llm_cost_usd", "notes",
]
VALID_STATUS = {"valid", "invalid", "rejected", "adopted", "holdout"}


class LedgerError(Exception):
    pass


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return repr(v)
    if isinstance(v, (np.floating,)):
        return "" if np.isnan(v) else repr(float(v))
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    return str(v)


def append_rows(path, rows: list[dict]) -> None:
    """Append rows; create the file with a header if absent. Never rewrites existing bytes."""
    path = Path(path)
    for r in rows:
        unknown = set(r) - set(LEDGER_COLUMNS)
        if unknown:
            raise LedgerError(f"unknown ledger columns: {sorted(unknown)}")
        st = r.get("status")
        if st not in (None, "") and st not in VALID_STATUS:
            raise LedgerError(f"bad status {st!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as fh:
            header = fh.readline().rstrip("\r\n")
        if header != ",".join(LEDGER_COLUMNS):
            raise LedgerError(f"ledger header mismatch in {path}; refusing to append")
        new = False
    else:
        new = True
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if new:
        w.writerow(LEDGER_COLUMNS)
    for r in rows:
        w.writerow([_fmt(r.get(c)) for c in LEDGER_COLUMNS])
    with path.open("a", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def read_ledger(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    return pd.read_csv(path, dtype={"run_id": str, "parent_run_id": str, "notes": str})


def trials_in_period(path, period: str) -> tuple[int, float]:
    """N = number of ledger trials (rows) in the period; V = variance of their monthly net Sharpe."""
    df = read_ledger(path)
    if df.empty:
        return 0, float("nan")
    sub = df[df["period"] == period]
    s = pd.to_numeric(sub["net_sharpe_m"], errors="coerce").dropna()
    n = int(len(sub))
    v = float(s.var(ddof=1)) if len(s) >= 2 else float("nan")
    return n, v


def trials_matching(path, period: str, experiment_type: str) -> tuple[int, float]:
    """Like trials_in_period, restricted to one experiment_type (E5: N for G5 counts mined_factor rows,
    including the ones rejected before scoring; V uses the rows that have a Sharpe)."""
    df = read_ledger(path)
    if df.empty:
        return 0, float("nan")
    sub = df[(df["period"] == period) & (df["experiment_type"] == experiment_type)]
    s = pd.to_numeric(sub["net_sharpe_m"], errors="coerce").dropna()
    return int(len(sub)), float(s.var(ddof=1)) if len(s) >= 2 else float("nan")


def sharpes_matching(path, period: str, experiment_type: str) -> list[float]:
    df = read_ledger(path)
    if df.empty:
        return []
    sub = df[(df["period"] == period) & (df["experiment_type"] == experiment_type)]
    return [float(x) for x in pd.to_numeric(sub["net_sharpe_m"], errors="coerce").dropna()]
