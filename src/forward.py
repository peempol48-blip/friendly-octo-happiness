"""E7.5 forward test (prereg Addendum E7.5): record monthly targets, score realised returns. Never gated.

`record` writes, once per month and never again, the target portfolios of the current index members:
Momentum Q5, Low Vol Q5, the static 0.50 mix and one portfolio per formula confirmed under E5. `score`
measures what each recorded portfolio earned until the next record, against the equal-weight members and
SPY. Nothing here enters a gate, a DSR or runs/ledger.csv; the forward ledger is its own append-only file.

Allowed only after holdout/.lock exists: the signals of the current month need prices from the holdout
years, which nothing may read before the human has opened the holdout once.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.manifest import utc_now, write_json

LEDGER_COLS = ["month", "as_of", "portfolio", "n_names", "targets_sha256", "created_utc"]
SCORE_COLS = ["month", "as_of", "next_as_of", "portfolio", "ret", "ew_ret", "spy_ret", "n_months_so_far"]
HISTORY_DAYS = 560            # calendar days of prices fetched before as_of (252 trading days and a margin)
SPY = "SPY"


class ForwardRefused(Exception):
    pass


# ----------------------------------------------------------------------------- inputs
def current_members(cfg, paths) -> list[str]:
    """Members in the last row of the pinned snapshot's constituents file, as price symbols."""
    from src.data.fetch import parse_constituents, yahoo_symbol

    fixture = cfg.data.constituents_repo == "fixture"
    raw = paths.snapshot_dir("fixture" if fixture else cfg.data.snapshot_id) / "raw"
    cons = parse_constituents(pd.read_csv(raw / "constituents.csv"), start=cfg.universe.start,
                              min_n=60 if fixture else 480, max_n=80 if fixture else 510)
    return sorted({yahoo_symbol(t) for t in cons.iloc[-1]["tickers"]})


def fixture_fetcher(paths):
    """fetcher(symbols, start, end) reading the fixture snapshot's raw price files (no network)."""
    from src.data.build_panel import read_price_csv

    raw = paths.snapshot_dir("fixture") / "raw"

    def fetch(symbols, start, end):
        out = {}
        for s in symbols:
            p = raw / "index" / f"{s}.csv" if s == SPY else raw / "prices" / f"{s}.csv"
            if p.exists():
                df = read_price_csv(p).loc[pd.Timestamp(start):pd.Timestamp(end)]
                if len(df):
                    out[s] = df
        return out

    return fetch


def yahoo_fetcher(cfg, cache_dir, log=print):
    """fetcher(symbols, start, end) downloading daily prices from Yahoo into `cache_dir` (real data)."""
    from src.data.build_panel import read_price_csv
    from src.data.fetch import _yahoo_session, download_prices, make_yf_downloader

    y = cfg.data.yfinance

    def fetch(symbols, start, end):
        dl = make_yf_downloader(_yahoo_session(log))
        download_prices(symbols, cache_dir, start=str(pd.Timestamp(start).date()),
                        end=str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()), downloader=dl,
                        batch_size=y.batch_size, sleep_s=y.sleep_s, max_retries=y.max_retries,
                        min_kept_share=0.0, log=log)
        out = {}
        for s in symbols:
            p = Path(cache_dir) / f"{s}.csv"
            if p.exists():
                df = read_price_csv(p).loc[:pd.Timestamp(end)]
                if len(df):
                    out[s] = df
        return out

    return fetch


def _require_open(paths) -> None:
    if not paths.holdout_lock.exists():
        raise ForwardRefused("ยังไม่ได้เปิด holdout: the forward test may start only after holdout/.lock exists "
                             "(the human opens the holdout once with `run_lab.py holdout`), because this "
                             "month's signals need prices from the holdout years")


def _long_panel(frames: dict) -> pd.DataFrame:
    from src.data.build_panel import adjust

    parts = []
    for sym, raw in frames.items():
        a = adjust(raw)
        a["id"] = sym
        parts.append(a.rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "id", "adj_close"])


def _confirmed(paths, snapshot_id) -> list[dict]:
    from src.mining.confirm import load_confirmations

    out, seen = [], set()
    for res in load_confirmations(paths):
        if str(res.get("snapshot_id")) != str(snapshot_id):
            continue
        for it in res["items"]:
            if it.get("confirmed") is True and it["hash"] not in seen:
                seen.add(it["hash"])
                out.append({"hash": it["hash"], "expr": it["expr"]})
    return out


def _eq(ids) -> pd.Series:
    ids = sorted(ids)
    return pd.Series(1.0 / len(ids), index=ids) if ids else pd.Series(dtype=float)


# ----------------------------------------------------------------------------- record
def record(cfg, paths, fetcher, as_of=None, log=print) -> Path:
    """Write forward/<YYYY-MM>/ (targets.csv, members.csv, meta.json) and append the forward ledger."""
    from src.mining.dsl import DSLError, parse, validate
    from src.mining.evaluate import factor_at
    from src.pit import Panel
    from src.signals import quintiles, score_month
    from src.weights import combine_stock_weights

    _require_open(paths)
    end = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(utc_now()[:10])
    members = current_members(cfg, paths)
    frames = fetcher([*members, SPY], end - pd.Timedelta(days=HISTORY_DAYS), end)
    stock_frames = {s: f for s, f in frames.items() if s in set(members)}
    long = _long_panel(stock_frames)
    if long.empty:
        raise ForwardRefused(f"no prices for the members: 0 priced, need at least {cfg.universe.min_eligible}")
    t = pd.Timestamp(long["date"].max())
    month = t.strftime("%Y-%m")
    d = paths.forward / month
    if (d / "targets.csv").exists():
        raise ForwardRefused(f"month {month} is already recorded ({d / 'targets.csv'}); a record is never overwritten")
    panel = Panel.from_long(long, holdout_start=cfg.holdout_start, allow_holdout=True)
    view = panel.view(t, allow_holdout=True)
    sc, skipped = score_month(view, members, cfg)
    n_priced = int(sc["priced"].sum())
    if n_priced < cfg.universe.min_eligible:
        raise ForwardRefused(f"only {n_priced} of {len(members)} members are priced at {t.date()}, fewer than "
                             f"universe.min_eligible = {cfg.universe.min_eligible}; nothing was written")
    if skipped["mom"] and skipped["lv"]:
        raise ForwardRefused("neither Momentum nor Low Vol has enough eligible names; nothing was written")

    ports: dict[str, pd.Series] = {}
    for f in ("mom", "lv"):
        if not skipped[f]:
            ports[f] = _eq(sc.index[sc[f"{f}_eligible"] & (sc[f"{f}_q"] == 5)])
    w_mom = 0.0 if skipped["mom"] else 1.0 if skipped["lv"] else float(cfg.weights_mom.static)
    ports["static"] = combine_stock_weights(w_mom, ports.get("mom", pd.Series(dtype=float)),
                                            ports.get("lv", pd.Series(dtype=float)))
    for c in _confirmed(paths, cfg.data.snapshot_id):
        try:
            node = parse(c["expr"])
            validate(node, cfg.mining)
        except DSLError:
            continue                              # confirmed under an older rule: not carried forward
        v = factor_at(view, members, node)
        v = v[sc["priced"].reindex(v.index).fillna(False).astype(bool) & np.isfinite(v)]
        if len(v) >= cfg.universe.min_eligible and v.nunique() >= 2:
            q = quintiles(v)
            ports[f"f_{c['hash']}"] = _eq(q.index[q == 5])

    rows = [(name, i, float(w)) for name, s in sorted(ports.items()) for i, w in s.sort_index().items() if w > 0]
    targets = pd.DataFrame(rows, columns=["portfolio", "id", "weight"])
    tmp = paths.forward / f"{month}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        with (tmp / "targets.csv").open("w", encoding="utf-8", newline="") as fh:
            targets.to_csv(fh, index=False, lineterminator="\n", float_format="%.12g")
        with (tmp / "members.csv").open("w", encoding="utf-8", newline="") as fh:
            pd.DataFrame({"id": sc.index, "priced": sc["priced"].astype(bool).values}).to_csv(
                fh, index=False, lineterminator="\n")
        sha = hashlib.sha256((tmp / "targets.csv").read_bytes()).hexdigest()
        created = utc_now()
        write_json(tmp / "meta.json", {
            "month": month, "as_of": str(t.date()), "created_utc": created, "targets_sha256": sha,
            "n_members": len(members), "n_priced": n_priced, "snapshot_id": cfg.data.snapshot_id,
            "portfolios": {k: int(len(v)) for k, v in sorted(ports.items())},
            "note": "forward test (prereg Addendum E7.5): never gated, never overwritten"})
        tmp.rename(d)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    led = paths.forward / "ledger.csv"
    new = not led.exists()
    with led.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if new:
            w.writerow(LEDGER_COLS)
        for name, s in sorted(ports.items()):
            w.writerow([month, str(t.date()), name, int((s > 0).sum()), sha, created])
    log(f"recorded {month} (as of {t.date()}): " + ", ".join(f"{k} {len(v)} names" for k, v in sorted(ports.items())))
    return d


# ----------------------------------------------------------------------------- score
def _months(paths) -> list[tuple[str, Path, dict]]:
    out = []
    if paths.forward.exists():
        for d in sorted(p for p in paths.forward.iterdir() if p.is_dir() and (p / "meta.json").exists()):
            out.append((d.name, d, json.loads((d / "meta.json").read_text(encoding="utf-8"))))
    return out


def score(cfg, paths, fetcher, log=print) -> pd.DataFrame:
    """Realised return of every recorded month that has a later record: from its as_of close to the next
    record's as_of close (a name with no later price keeps its last close). Rewrites forward/scores.csv."""
    _require_open(paths)
    months = _months(paths)
    rows = []
    if len(months) >= 2:
        ids = set()
        for _m, d, _meta in months[:-1]:
            ids |= set(pd.read_csv(d / "members.csv")["id"].astype(str))
        start = pd.Timestamp(months[0][2]["as_of"]) - pd.Timedelta(days=10)
        end = pd.Timestamp(months[-1][2]["as_of"])
        frames = fetcher([*sorted(ids), SPY], start, end)
        px = pd.DataFrame({s: f["Adj Close"] for s, f in frames.items()}).sort_index().ffill()
        counts: dict[str, int] = {}
        for (m, d, meta), (_m2, _d2, nxt) in zip(months[:-1], months[1:], strict=True):
            a, b = pd.Timestamp(meta["as_of"]), pd.Timestamp(nxt["as_of"])
            p0, p1 = px.loc[:a].iloc[-1], px.loc[:b].iloc[-1]
            ret = (p1 / p0 - 1.0)
            mem = pd.read_csv(d / "members.csv")
            priced = mem.loc[mem["priced"].astype(bool), "id"].astype(str)
            ew = float(ret.reindex(priced).dropna().mean())
            spy = float(ret[SPY]) if SPY in ret.index and np.isfinite(ret[SPY]) else float("nan")
            t = pd.read_csv(d / "targets.csv")
            for name, g in t.groupby("portfolio"):
                w = g.set_index("id")["weight"]
                r = float((w * ret.reindex(w.index).fillna(0.0)).sum())
                counts[name] = counts.get(name, 0) + 1
                rows.append((m, meta["as_of"], nxt["as_of"], name, r, ew, spy, counts[name]))
    out = pd.DataFrame(rows, columns=SCORE_COLS)
    paths.forward.mkdir(parents=True, exist_ok=True)
    with (paths.forward / "scores.csv").open("w", encoding="utf-8", newline="") as fh:
        out.to_csv(fh, index=False, lineterminator="\n", float_format="%.12g")
    log(f"scored {out['month'].nunique() if len(out) else 0} recorded month(s); {len(months)} recorded in total")
    return out
