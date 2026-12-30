"""E5 results store: runs/mining/<session_id>/ with candidates.csv, series.csv and session.json.

The ledger (runs/ledger.csv) stays the record of trials; this store keeps the per-formula detail the app
and later commands read. A session file is rewritten after every candidate, so a crash keeps the rows
evaluated so far.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import runs
from src.manifest import utc_now, write_json

CANDIDATE_COLS = [
    "session_id", "idx", "created_utc", "snapshot_id", "period", "actor", "source", "round", "family",
    "expr", "canonical", "hash", "hypothesis", "rationale", "status", "reason",
    "length", "depth", "n_consts", "max_window", "history",
    "ic_mean", "ic_t", "icir", "ic_n", "q5q1_mean", "q5q1_t", "q5q1_n", "q1", "q2", "q3", "q4", "q5",
    "active_sharpe_m", "active_gross_sharpe_m", "active_mean", "active_n",
    "corr_mom", "corr_lv", "corr_passed_max", "coverage", "turnover", "causality",
    "dsr", "dsr_n", "g5_pass", "g5_reasons", "llm_cost_usd",
]
SERIES_COLS = ["session_id", "hash", "date", "n", "coverage", "ic", "q5_q1", "active", "active_gross"]
_STR = {c: str for c in ("session_id", "snapshot_id", "period", "actor", "source", "expr", "canonical", "hash",
                         "hypothesis", "rationale", "status", "reason", "g5_reasons", "family")}


def mining_dir(paths) -> Path:
    return paths.runs / "mining"


def new_session(paths, kind: str, meta: dict | None = None) -> Path:
    base = f"{utc_now().replace('-', '').replace(':', '').replace('Z', '')}_{kind}"
    sid, k = base, 1
    while (mining_dir(paths) / sid).exists():
        k += 1
        sid = f"{base}_{k}"
    d = mining_dir(paths) / sid
    d.mkdir(parents=True)
    write_json(d / "session.json", {"session_id": sid, "kind": kind, "created_utc": utc_now(),
                                    "data_hash": runs.data_fingerprint(paths), **(meta or {})})
    return d


def update_session(session_dir: Path, **fields) -> None:
    p = Path(session_dir) / "session.json"
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    data.update(fields)
    write_json(p, data)


def _bools(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("g5_pass", "causality"):
        if c in df.columns:
            df[c] = df[c].map(lambda v: str(v).strip().lower() == "true" if pd.notna(v) and str(v) != "" else None)
    return df


def save_candidates(session_dir: Path, rows: list[dict]) -> Path:
    p = Path(session_dir) / "candidates.csv"
    pd.DataFrame(rows).reindex(columns=CANDIDATE_COLS).to_csv(p, index=False, lineterminator="\n")
    return p


def save_series(session_dir: Path, frames: list[pd.DataFrame]) -> Path:
    p = Path(session_dir) / "series.csv"
    frames = [f for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SERIES_COLS)
    df.reindex(columns=SERIES_COLS).to_csv(p, index=False, lineterminator="\n")
    return p


def read_session(session_dir: Path) -> tuple[list[dict], list[pd.DataFrame]]:
    d = Path(session_dir)
    rows = []
    if (d / "candidates.csv").exists():
        rows = _bools(pd.read_csv(d / "candidates.csv", dtype=_STR, keep_default_na=False,
                                  na_values=[""])).to_dict("records")
    frames = [pd.read_csv(d / "series.csv", dtype={"session_id": str, "hash": str})] \
        if (d / "series.csv").exists() else []
    return rows, frames


def on_current_data(paths, record: dict) -> bool:
    """True when a stored result (session, placebo, confirmation) was computed on the data now on disk."""
    return record.get("data_hash") == runs.data_fingerprint(paths)


def load_candidates(paths, snapshot_id: str | None = None) -> pd.DataFrame:
    """All stored candidates; with `snapshot_id` only those of that snapshot computed on the data now on disk
    (a confirmed override changes the data but not the snapshot)."""
    files = sorted(mining_dir(paths).glob("*/candidates.csv"))
    if snapshot_id is not None:
        files = [f for f in files
                 if on_current_data(paths, json.loads((f.parent / "session.json").read_text(encoding="utf-8")))]
    frames = [pd.read_csv(f, dtype=_STR, keep_default_na=False, na_values=[""]) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=CANDIDATE_COLS)
    df = _bools(pd.concat(frames, ignore_index=True))
    if snapshot_id is not None:
        df = df[df["snapshot_id"] == str(snapshot_id)]
    return df.sort_values(["created_utc", "session_id", "idx"], kind="stable").reset_index(drop=True)


def load_series(paths, hashes=None) -> pd.DataFrame:
    files = sorted(mining_dir(paths).glob("*/series.csv"))
    frames = [pd.read_csv(f, dtype={"session_id": str, "hash": str}, parse_dates=["date"]) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=SERIES_COLS)
    df = pd.concat(frames, ignore_index=True)
    return df[df["hash"].isin(list(hashes))] if hashes is not None else df


def passed(paths, snapshot_id: str, mcfg=None) -> pd.DataFrame:
    """G5 passers of this snapshot, in evaluation order (first evaluation of each hash). With `mcfg`
    (cfg.mining) a stored pass counts only while its formula is still valid under the current formula
    language, so a pass recorded before the unit rule can never reach a later step."""
    df = load_candidates(paths, snapshot_id)
    if df.empty:
        return df
    df = df[(df["status"] == "evaluated") & (df["g5_pass"] == True)]  # noqa: E712 - object column
    if mcfg is not None and len(df):
        from src.mining.dsl import DSLError, parse, validate

        def still_valid(expr) -> bool:
            try:
                validate(parse(str(expr)), mcfg)
            except DSLError:
                return False
            return True

        df = df[df["expr"].map(still_valid).astype(bool)]
    return df.drop_duplicates("hash", keep="first").reset_index(drop=True)


def passed_hashes(paths, snapshot_id: str) -> list[str]:
    return passed(paths, snapshot_id)["hash"].tolist()
