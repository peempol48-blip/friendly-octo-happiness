"""Build the research panel from a raw snapshot (CLAUDE.md §9.3).

Outputs (dev data only, dates <= day before holdout start):
    data/processed/calendar.parquet, universe.parquet, panel_dev.parquet, price_status.parquet,
    build_manifest.json
    data/ticker_map_candidates.csv, data/data_quality.csv, data/README_data.md (auto section)
    holdout/panel_holdout.parquet   (only its sha256 and row count are recorded)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.checks import check_flags, load_identity
from src.data.fetch import parse_constituents, parse_dtb3, parse_french_mom, yahoo_symbol
from src.data.snapshot import load_snapshot_manifest
from src.manifest import determinism_hash, sha256_bytes, sha256_file, utc_now, write_json

DEV_FILES = ("panel_dev.parquet", "universe.parquet", "price_status.parquet", "calendar.parquet")
MARKET_IDS = ("^GSPC", "SPY", "DTB3", "FF_MOM")
PANEL_COLS = ["date", "id", "open", "close", "adj_close", "adj_open", "adj_high", "adj_low", "volume",
              "dividends", "splits"]
OVERRIDE_FIELDS = {"open": "Open", "high": "High", "low": "Low", "close": "Close",
                   "adj_close": "Adj Close", "volume": "Volume", "exclude": None,
                   "exclude_until": None, "event_return": None}
SERIES_FIELDS = ("exclude", "exclude_until", "event_return")   # act on the series, not on one cell
# Data-hygiene flag (not a research rule): an S&P 500 member whose Yahoo series trades less than this
# median daily dollar volume while it is a member is probably a different security under the same
# ticker. Flagged for the human (data_quality.csv, overrides_suggested.csv); never excluded silently.
SUSPECT_MEDIAN_DOLLAR_VOLUME = 5.0e6


class BuildError(Exception):
    pass


# ----------------------------------------------------------------------------- readers
def read_price_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    df.index = pd.DatetimeIndex(df.index).normalize()
    return df[~df.index.duplicated(keep="last")]


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False, lineterminator="\n")


def _read_confirmed(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    except pd.errors.EmptyDataError as e:
        raise BuildError(f"{path} is empty, so every confirmed row is gone. Restore it (git checkout -- "
                         f"data/{path.name}), or delete the file if nothing is confirmed") from e


def input_hashes(paths) -> dict[str, str | None]:
    """Hash of each file the human confirms (line endings ignored); None = no such file."""
    return {n: sha256_bytes((paths.data / n).read_bytes().replace(b"\r\n", b"\n")) if (paths.data / n).exists()
            else None for n in ("overrides.csv", "ticker_map.csv")}


def load_ticker_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    m = _read_confirmed(path)
    if not {"old", "new"} <= set(m.columns):
        raise BuildError(f"{path} needs columns old,new")
    return {r.old.strip(): r.new.strip() for r in m.itertuples() if r.old.strip() and r.new.strip()}


def load_overrides(path: Path) -> pd.DataFrame:
    cols = ["id", "date", "field", "value", "reason"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    o = _read_confirmed(path)
    if not set(cols) <= set(o.columns):
        raise BuildError(f"{path} needs columns {cols}")
    if (o["reason"].str.strip() == "").any():
        raise BuildError(f"every row in {path} needs a reason")
    bad = set(o["field"]) - set(OVERRIDE_FIELDS)
    if bad:
        raise BuildError(f"{path}: unknown override fields {sorted(bad)}")
    excl = o["field"] == "exclude"
    o["date"] = pd.to_datetime(o["date"].where(~excl, None), errors="coerce")
    if o.loc[~excl, "date"].isna().any():
        raise BuildError(f"{path}: rows other than `exclude` need a valid date")
    ev = o[o["field"] == "event_return"]
    val = pd.to_numeric(ev["value"], errors="coerce")
    if not (np.isfinite(val) & (val > -1)).all():
        bad_ids = sorted(ev.loc[~(np.isfinite(val) & (val > -1)), "id"])
        raise BuildError(f"{path}: event_return needs a return above -1 as its value ({', '.join(bad_ids)})")
    return o


def set_event_return(raw: pd.DataFrame, sym: str, day: pd.Timestamp, value: float) -> pd.DataFrame:
    """Rescale Adj Close before `day` so that the day's adjusted return equals `value`. Prices from `day` on and
    every other daily return stay as they are."""
    a = raw["Adj Close"]
    prev = a.loc[a.index < day].last_valid_index()
    if day not in raw.index or prev is None or not np.isfinite(a.loc[day]):
        raise BuildError(f"event_return for {sym} on {day.date()}: no price on that day or before it")
    out = raw.copy()
    out.loc[out.index < day, "Adj Close"] *= a.loc[day] / (a.loc[prev] * (1.0 + value))
    return out


# ----------------------------------------------------------------------------- calendar
def make_calendar(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    d = pd.DatetimeIndex(trading_days).sort_values()
    per = d.to_period("M")
    nxt = pd.Series(d[1:].tolist() + [pd.NaT])
    is_me = np.zeros(len(d), dtype=bool)
    is_me[:-1] = per[:-1] != per[1:]  # last trading day of a month that has a later trading day
    return pd.DataFrame({"date": d, "is_month_end": is_me, "next_date": nxt.values})


# ----------------------------------------------------------------------------- membership
def membership_rows(cons: pd.DataFrame, universe_start, tmap: dict[str, str]) -> list[tuple]:
    """[(effective_date, {id: raw_ticker})] from the row in force at universe start onward."""
    start = pd.Timestamp(universe_start)
    eff = cons.loc[cons["date"] <= start, "date"]
    first = eff.max() if len(eff) else cons["date"].min()
    out = []
    for r in cons[cons["date"] >= first].itertuples():
        ids = {}
        for t in r.tickers:
            new = tmap.get(t, t)
            ids.setdefault(yahoo_symbol(new), t)
        out.append((max(pd.Timestamp(r.date), start), ids))
    return out


def members_at(rows: list[tuple], t: pd.Timestamp) -> dict[str, str]:
    cur = {}
    for d, ids in rows:
        if d <= t:
            cur = ids
        else:
            break
    return cur


def spell_starts(rows: list[tuple]) -> dict[str, list[pd.Timestamp]]:
    starts: dict[str, list[pd.Timestamp]] = {}
    prev: set[str] = set()
    for d, ids in rows:
        for i in set(ids) - prev:
            starts.setdefault(i, []).append(d)
        prev = set(ids)
    return starts


def ticker_candidates(cons: pd.DataFrame, universe_start, available: set[str],
                      first_dates: dict[str, pd.Timestamp]) -> pd.DataFrame:
    """Removal of X and addition of Y on the same day, where X has no Yahoo data."""
    start = pd.Timestamp(universe_start)
    eff = cons.loc[cons["date"] <= start, "date"]
    first = eff.max() if len(eff) else cons["date"].min()
    sub = cons[cons["date"] >= first].reset_index(drop=True)
    recs = []
    for k in range(1, len(sub)):
        a, b = set(sub.loc[k - 1, "tickers"]), set(sub.loc[k, "tickers"])
        removed, added = sorted(a - b), sorted(b - a)
        d = sub.loc[k, "date"]
        for x in removed:
            if yahoo_symbol(x) in available:
                continue
            for y in added:
                fy = first_dates.get(yahoo_symbol(y))
                recs.append({"date": d.date().isoformat(), "old": x, "new": y,
                             "new_has_data": yahoo_symbol(y) in available,
                             "new_first_date": fy.date().isoformat() if fy is not None else "",
                             "new_history_before_date": bool(fy is not None and fy < d)})
    return pd.DataFrame(recs, columns=["date", "old", "new", "new_has_data", "new_first_date",
                                       "new_history_before_date"])


# ----------------------------------------------------------------------------- prices
def quality_flags(sym: str, raw: pd.DataFrame, ov_dates: set[pd.Timestamp], last_day) -> list[dict]:
    raw = raw.loc[:last_day]
    out = []
    px = raw[["Open", "Close", "Adj Close"]]
    for d in raw.index[(px <= 0).any(axis=1)]:
        out.append({"id": sym, "date": d, "end_date": d, "flag": "price_le_0",
                    "value": float(px.loc[d].min()), "overridden": d in ov_dates})
    c = raw["Close"].where(raw["Close"] > 0)
    ret = c / c.shift(1) - 1
    split = raw["Stock Splits"].fillna(0) != 0
    for d in raw.index[(ret.abs() > 0.5) & ~split]:
        out.append({"id": sym, "date": d, "end_date": d, "flag": "abs_ret_gt_50_no_split",
                    "value": float(ret.loc[d]), "overridden": d in ov_dates})
    z = (raw["Volume"].fillna(-1) == 0).astype(int).values
    i = 0
    while i < len(z):
        if z[i]:
            j = i
            while j + 1 < len(z) and z[j + 1]:
                j += 1
            if j - i + 1 > 5:
                days = raw.index[i:j + 1]
                out.append({"id": sym, "date": days[0], "end_date": days[-1], "flag": "zero_volume_gt5d",
                            "value": float(j - i + 1), "overridden": any(x in ov_dates for x in days)})
            i = j + 1
        else:
            i += 1
    return out


def adjust(raw: pd.DataFrame) -> pd.DataFrame:
    close = raw["Close"]
    adj = raw["Adj Close"] / close.where(close != 0)
    return pd.DataFrame({
        "open": raw["Open"], "close": close, "adj_close": raw["Adj Close"],
        "adj_open": raw["Open"] * adj, "adj_high": raw["High"] * adj, "adj_low": raw["Low"] * adj,
        "volume": raw["Volume"],
        "dividends": raw["Dividends"].fillna(0.0), "splits": raw["Stock Splits"].fillna(0.0),
    }, index=raw.index).astype("float64")


def price_status(adj_close: pd.DataFrame, calendar: pd.DatetimeIndex, data_end, pending_days: int) -> pd.DataFrame:
    """Status of every stock with prices, judged against the last trading day <= data_end."""
    cal = calendar[calendar <= pd.Timestamp(data_end)]
    last_day = cal[-1]
    pos = {d: i for i, d in enumerate(cal)}
    recs = []
    for sym in adj_close.columns:
        s = adj_close[sym].loc[:last_day]
        valid = s.dropna()
        if valid.empty:
            continue
        first, last = valid.index[0], valid.index[-1]
        k = pos[last_day] - pos[last]
        if k == 0:
            status, exit_date = "active", pd.NaT
        elif k > pending_days:
            status, exit_date = "terminated", cal[pos[last] + 1]
        else:
            status, exit_date = "pending", pd.NaT
        window = s.loc[first:last]
        recs.append({"id": sym, "first_date": first, "last_date": last, "status": status,
                     "exit_date": exit_date, "n_gap_days": int(window.isna().sum())})
    return pd.DataFrame(recs, columns=["id", "first_date", "last_date", "status", "exit_date", "n_gap_days"])


# ----------------------------------------------------------------------------- main
def build(cfg, paths, snapshot_id: str, log=print) -> dict:
    snap = paths.snapshot_dir(snapshot_id)
    raw_dir = snap / "raw"
    if not raw_dir.exists():
        raise BuildError(f"snapshot {snapshot_id} not found at {snap}")
    smf = load_snapshot_manifest(snap)
    holdout_start, dev_end = cfg.holdout_start, cfg.dev_end
    started = utc_now()

    gspc = read_price_csv(raw_dir / "index" / "GSPC.csv")
    trading = pd.DatetimeIndex(gspc.index)
    calendar = make_calendar(trading)
    cal_idx = pd.DatetimeIndex(calendar["date"])

    fixture = cfg.data.constituents_repo == "fixture"
    min_n, max_n = (60, 80) if fixture else (480, 510)
    cons = parse_constituents(pd.read_csv(raw_dir / "constituents.csv"), start=cfg.universe.start,
                              min_n=min_n, max_n=max_n)

    price_files = {p.stem: p for p in (raw_dir / "prices").glob("*.csv")}
    available = set(price_files)
    inputs = input_hashes(paths)
    tmap = load_ticker_map(paths.data / "ticker_map.csv")
    overrides = load_overrides(paths.data / "overrides.csv")

    rows = membership_rows(cons, cfg.universe.start, tmap)
    needed = sorted({i for _, ids in rows for i in ids})

    # ---- stock prices --------------------------------------------------------
    excluded = set(overrides.loc[(overrides["field"] == "exclude")
                                 & overrides["value"].str.strip().str.lower().isin(["true", "1", "yes"]), "id"])
    cut = overrides[overrides["field"] == "exclude_until"].groupby("id")["date"].max().to_dict()
    frames, flags, first_dates, dollar_vol = [], [], {}, {}
    for sym in sorted(available):
        raw = read_price_csv(price_files[sym])
        raw = raw[raw.index.isin(cal_idx)]
        if raw.empty:
            continue
        first_dates[sym] = raw.index[0]
        if sym not in needed:
            continue
        dollar_vol[sym] = (raw["Close"] * raw["Volume"]).loc[:dev_end]
        if sym in excluded:
            continue
        ov = overrides[(overrides["id"] == sym) & ~overrides["field"].isin(SERIES_FIELDS)]
        flags += quality_flags(sym, raw, set(ov["date"]), dev_end)
        raw = raw.copy()
        for r in ov.itertuples():
            val = float("nan") if r.value.strip().lower() in ("nan", "") else float(r.value)
            if r.date in raw.index:
                raw.loc[r.date, OVERRIDE_FIELDS[r.field]] = val
        events = overrides[(overrides["id"] == sym) & (overrides["field"] == "event_return")]
        for r in events.sort_values("date").itertuples():
            raw = set_event_return(raw, sym, r.date, float(r.value))
        if sym in cut:
            raw = raw[raw.index > cut[sym]]
            if raw.empty:
                continue
        a = adjust(raw)
        a["id"] = sym
        frames.append(a.rename_axis("date").reset_index())
    stocks = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PANEL_COLS)

    cands = ticker_candidates(cons, cfg.universe.start, available, first_dates)
    _write_csv(cands, paths.data / "ticker_map_candidates.csv")

    # ---- market series --------------------------------------------------------
    mk = []
    g = adjust(gspc[gspc.index.isin(cal_idx)])
    g["id"] = "^GSPC"
    mk.append(g.rename_axis("date").reset_index())
    spy = read_price_csv(raw_dir / "index" / "SPY.csv")
    s = adjust(spy[spy.index.isin(cal_idx)])
    s["id"] = "SPY"
    mk.append(s.rename_axis("date").reset_index())
    dtb3 = parse_dtb3((raw_dir / "dtb3.csv").read_text(encoding="utf-8"))
    dtb3 = dtb3.reindex(dtb3.index.union(cal_idx)).ffill().reindex(cal_idx)
    mk.append(pd.DataFrame({"date": cal_idx, "id": "DTB3", "close": dtb3.values}))
    ff = parse_french_mom((raw_dir / "F-F_Momentum_Factor_CSV.zip").read_bytes())
    me = calendar.assign(per=cal_idx.to_period("M")).groupby("per")["date"].max()
    ff = ff[ff.index.isin(me.index)]
    mk.append(pd.DataFrame({"date": me.loc[ff.index].values, "id": "FF_MOM", "close": ff.values}))
    market = pd.concat(mk, ignore_index=True)

    panel = pd.concat([stocks, market], ignore_index=True)
    for c in PANEL_COLS:
        if c not in panel.columns:
            panel[c] = np.nan
    panel = panel[PANEL_COLS]
    num = PANEL_COLS[2:]
    panel[num] = panel[num].astype("float64")
    panel = panel.sort_values(["date", "id"]).reset_index(drop=True)

    dev = panel[panel["date"] <= dev_end].reset_index(drop=True)
    hold = panel[panel["date"] >= holdout_start].reset_index(drop=True)

    paths.processed.mkdir(parents=True, exist_ok=True)
    paths.holdout_dir.mkdir(parents=True, exist_ok=True)
    dev.to_parquet(paths.processed / "panel_dev.parquet", index=False)
    hold.to_parquet(paths.holdout_panel, index=False)
    hold_rows = int(len(hold))
    del hold

    # ---- status, universe (dev only) ------------------------------------------
    dev_stocks = dev[~dev["id"].isin(MARKET_IDS)]
    adj_wide = dev_stocks.pivot(index="date", columns="id", values="adj_close").reindex(
        cal_idx[cal_idx <= dev_end])
    status = price_status(adj_wide, cal_idx, dev_end, cfg.data.end_of_data_pending_days)
    status.to_parquet(paths.processed / "price_status.parquet", index=False)
    st = status.set_index("id")

    cal_dev = calendar[calendar["date"] <= dev_end].reset_index(drop=True)
    cal_dev.to_parquet(paths.processed / "calendar.parquet", index=False)
    month_ends = cal_dev.loc[cal_dev["is_month_end"] & (cal_dev["date"] >= pd.Timestamp(cfg.universe.start)),
                             "date"]
    starts = spell_starts(rows)
    gap = cfg.data.ticker_reuse_gap_days
    urecs = []
    for t in month_ends:
        for i, rawtk in members_at(rows, t).items():
            priced = bool(i in adj_wide.columns and pd.notna(adj_wide.at[t, i]))
            reason = ""
            if not priced:
                if i in excluded or (i in cut and t <= cut[i]):
                    reason = "override_excluded"
                elif i not in available:
                    reason = "no_yahoo_data"
                elif i not in st.index or t < st.at[i, "first_date"]:
                    sp = max([d for d in starts.get(i, [t]) if d <= t], default=t)
                    fd = first_dates.get(i)
                    reason = "ticker_reuse" if fd is not None and (fd - sp).days > gap else "late_history"
                elif t > st.at[i, "last_date"]:
                    reason = str(st.at[i, "status"]) if st.at[i, "status"] != "active" else "gap"
                else:
                    reason = "gap"
            urecs.append({"date": t, "id": i, "raw_ticker": rawtk, "priced": priced, "missing_reason": reason})
    universe = pd.DataFrame(urecs, columns=["date", "id", "raw_ticker", "priced", "missing_reason"])
    universe = universe.sort_values(["date", "id"]).reset_index(drop=True)
    universe.to_parquet(paths.processed / "universe.parquet", index=False)

    # ---- quality flags (incl. likely other-security series) -------------------
    spans = universe.groupby("id")["date"].agg(["min", "max"])
    try:
        notes = load_identity(paths.data / "identity_notes.csv")
    except ValueError as e:
        raise BuildError(str(e)) from e
    # decided = excluded, masked for the whole membership, or checked and kept as the real company
    decided = excluded | {i for i, c in cut.items() if i in spans.index and c >= spans.at[i, "max"]} \
        | set(notes.loc[notes["action"] == "keep", "id"])
    suggested = []
    for i, (lo, hi) in spans.iterrows():
        dv = dollar_vol.get(i)
        if dv is None:
            continue
        med = float(dv.loc[lo - pd.offsets.MonthBegin(1):hi].median())
        if np.isfinite(med) and med < SUSPECT_MEDIAN_DOLLAR_VOLUME:
            flags.append({"id": i, "date": lo, "end_date": hi, "flag": "low_dollar_volume", "value": med,
                          "overridden": i in decided})
            if i not in decided:
                suggested.append({"id": i, "date": "all", "field": "exclude", "value": "true",
                                  "reason": f"median daily dollar volume {med:,.0f} while a member: likely a "
                                            "different security under this ticker (check before excluding)"})
    fixed = set(overrides.loc[overrides["field"] == "event_return", ["id", "date"]].itertuples(index=False, name=None))
    flags += [{**f, "overridden": (f["id"], f["date"]) in fixed} for f in check_flags(dev_stocks, universe)]
    qcols = ["id", "date", "end_date", "flag", "value", "overridden"]
    q = pd.DataFrame(flags, columns=qcols)
    q = q[q["date"] <= dev_end].sort_values(["date", "id", "flag"]).reset_index(drop=True)
    _write_csv(q.assign(date=q["date"].dt.date, end_date=pd.to_datetime(q["end_date"]).dt.date),
               paths.data / "data_quality.csv")
    _write_csv(pd.DataFrame(suggested, columns=["id", "date", "field", "value", "reason"]),
               paths.data / "overrides_suggested.csv")

    bm = {
        "snapshot_id": snapshot_id,
        "snapshot_data_end": smf.get("data_end"),
        "started_utc": started,
        "finished_utc": utc_now(),
        "dev_end": str(dev_end.date()),
        "holdout": {"sha256": sha256_file(paths.holdout_panel), "rows": hold_rows},
        "determinism": {
            "panel_dev": determinism_hash(dev, ["date", "id"]),
            "universe": determinism_hash(universe, ["date", "id"]),
            "calendar": determinism_hash(cal_dev, ["date"]),
            "price_status": determinism_hash(status, ["id"]),
        },
        "inputs": inputs,
        "files": {n: sha256_file(paths.processed / n) for n in DEV_FILES},
        "counts": {"tickers_in_universe": len(needed), "with_prices": len(set(needed) & available),
                   "ticker_map_rows": len(tmap), "candidates": len(cands), "quality_flags": len(q),
                   "dev_rows": int(len(dev))},
    }
    write_json(paths.processed / "build_manifest.json", bm)
    _write_readme_data(paths, smf, bm, universe, status, q)
    log(f"panel_dev: {len(dev)} rows; universe months: {universe['date'].nunique()}; "
        f"holdout rows sealed: {hold_rows}")
    return bm


def _write_readme_data(paths, smf, bm, universe, status, q) -> None:
    p = paths.data / "README_data.md"
    auto = [
        "<!-- AUTO: written by build_panel.py; edits above the marker line are kept -->",
        "## Build summary (auto)",
        "",
        f"- Snapshot: `{bm['snapshot_id']}`, data_end {bm['snapshot_data_end']}; constituents file "
        f"`{smf.get('constituents_file', '?')}` (blob sha `{smf.get('constituents_sha', '?')}`).",
        f"- Tickers ever in the universe: {bm['counts']['tickers_in_universe']}; with Yahoo prices: "
        f"{bm['counts']['with_prices']}; confirmed ticker-map rows: {bm['counts']['ticker_map_rows']}; "
        f"rename candidates for review: {bm['counts']['candidates']}.",
        f"- Price status (dev window): " + ", ".join(
            f"{k} {v}" for k, v in status["status"].value_counts().sort_index().items()) + ".",
        f"- Missing member-months by reason: " + (", ".join(
            f"{k} {v}" for k, v in universe.loc[~universe['priced'], 'missing_reason'].value_counts().items())
            or "none") + ".",
        f"- Quality flags (dev window): " + (", ".join(
            f"{k} {v}" for k, v in q["flag"].value_counts().items()) or "none") + ".",
        "",
    ]
    head = ""
    if p.exists():
        text = p.read_text(encoding="utf-8")
        head = text.split("<!-- AUTO:")[0]
    if not head.strip():
        head = "# Data notes\n\nQuirks found in the raw sources are recorded here by hand.\n\n"
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(head.rstrip() + "\n\n" + "\n".join(auto) + "\n")
