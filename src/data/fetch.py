"""Raw data download (CLAUDE.md §9.1). Network access lives only here.

Prices come from yfinance in batches with backoff, cached per ticker so a fetch can resume.
A batch failure falls back to per-ticker retries, and the run refuses to finish when most
tickers came back empty (that is a rate limit, not a wave of delistings).
"""

from __future__ import annotations

import io
import re
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.data.snapshot import snapshot_id_for, write_snapshot_manifest

GITHUB_CONTENTS = "https://api.github.com/repos/{repo}/contents"
FRED_DTB3 = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
FRENCH_MOM = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
              "F-F_Momentum_Factor_CSV.zip")
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
CONSTITUENTS_PREFIX = "S&P 500 Historical Components & Changes"
USER_AGENT = "sp500-factor-lab/0.1 (research script)"


class FetchError(Exception):
    pass


# --------------------------------------------------------------------------- constituents
def pick_constituents_file(listing: list[dict]) -> dict:
    cands = [f for f in listing if f.get("type", "file") == "file"
             and f.get("name", "").startswith(CONSTITUENTS_PREFIX) and f["name"].endswith(".csv")]
    if not cands:
        raise FetchError(f"no file starting with {CONSTITUENTS_PREFIX!r} in the repo listing")
    updated = [f for f in cands if "Updated" in f["name"]]
    pool = updated or cands
    return sorted(pool, key=lambda f: f["name"])[-1]


def parse_constituents(df: pd.DataFrame, start, min_n: int, max_n: int) -> pd.DataFrame:
    """Rows (date, tickers list). From `start` on, every row must hold min_n..max_n tickers."""
    if not {"date", "tickers"} <= set(df.columns):
        raise FetchError(f"constituents file needs columns date,tickers; got {list(df.columns)}")
    out = pd.DataFrame({"date": pd.to_datetime(df["date"]),
                        "tickers": [sorted({t.strip() for t in str(s).split(",") if t.strip()})
                                    for s in df["tickers"]]})
    out = out.sort_values("date").reset_index(drop=True)
    chk = out[out["date"] >= pd.Timestamp(start)]
    bad = chk[[not (min_n <= len(t) <= max_n) for t in chk["tickers"]]]
    if len(bad):
        first = bad.iloc[0]
        raise FetchError(f"constituents row {first['date'].date()} has {len(first['tickers'])} tickers, "
                         f"outside {min_n}-{max_n} ({len(bad)} bad rows)")
    return out


def yahoo_symbol(ticker: str) -> str:
    return ticker.strip().replace(".", "-")


# --------------------------------------------------------------------------- rates, French
def parse_dtb3(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), na_values=["."], keep_default_na=True)
    date_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
    s = pd.Series(pd.to_numeric(df["DTB3"], errors="coerce").values,
                  index=pd.to_datetime(df[date_col]), name="dtb3")
    return (s.ffill() / 100.0).astype("float64")


def parse_french_mom(zip_bytes: bytes) -> pd.Series:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        text = z.read(name).decode("latin-1")
    vals, started = {}, False
    for line in text.splitlines():
        m = re.match(r"^\s*(\d{6})\s*,\s*(-?\d+(?:\.\d+)?)\s*$", line)
        if m:
            started = True
            vals[pd.Period(f"{m.group(1)[:4]}-{m.group(1)[4:]}", freq="M")] = float(m.group(2)) / 100.0
        elif started:
            break  # end of the monthly block
    if not vals:
        raise FetchError("French file has no monthly YYYYMM block")
    s = pd.Series(vals, name="ff_mom").sort_index()
    return s.where(s > -0.9999)  # -99.99 = missing


# --------------------------------------------------------------------------- prices
@dataclass
class DownloadResult:
    kept: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame | None:
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    for c in PRICE_COLUMNS:
        if c not in df.columns:
            df[c] = 0.0 if c in ("Dividends", "Stock Splits") else np.nan
    df = df[PRICE_COLUMNS]
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"], how="all")
    if len(df) == 0:
        return None
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, lineterminator="\n", float_format="%.8g")
    tmp.replace(path)


def download_prices(symbols, out_dir, *, start, end, downloader, batch_size: int, sleep_s: float,
                    max_retries: int, min_kept_share: float = 0.5, log=print) -> DownloadResult:
    """downloader(symbols, start, end) -> {symbol: DataFrame}. Results cached as out_dir/<sym>.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = list(dict.fromkeys(symbols))
    todo = [s for s in symbols if not (out_dir / f"{s}.csv").exists()]
    got: dict[str, bool] = {s: True for s in symbols if s not in todo}
    failed_batch: list[str] = []
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        res = None
        for attempt in range(max_retries):
            try:
                res = downloader(batch, start, end)
                break
            except Exception as e:  # noqa: BLE001 - network layer, any failure means retry
                log(f"  batch {i // batch_size + 1}: attempt {attempt + 1} failed: {e}")
                time.sleep(sleep_s * (2 ** attempt))
        if res is None:
            failed_batch += batch
            continue
        for s in batch:
            df = _clean_frame(res.get(s))
            if df is not None:
                _save(df, out_dir / f"{s}.csv")
                got[s] = True
            else:
                failed_batch.append(s)
        time.sleep(sleep_s)
    # per-ticker retry for everything a batch did not deliver
    missing = []
    for s in failed_batch:
        ok = False
        for attempt in range(max_retries):
            try:
                df = _clean_frame(downloader([s], start, end).get(s))
            except Exception as e:  # noqa: BLE001
                log(f"  {s}: attempt {attempt + 1} failed: {e}")
                time.sleep(sleep_s * (2 ** attempt))
                continue
            if df is not None:
                _save(df, out_dir / f"{s}.csv")
                ok = True
            break  # an empty answer from a single-ticker call is final
        if ok:
            got[s] = True
        else:
            missing.append(s)
    kept = [s for s in symbols if got.get(s)]
    share = len(kept) / max(1, len(symbols))
    log(f"  prices kept: {len(kept)} of {len(symbols)} ({share:.1%}); missing {len(missing)}")
    if share < min_kept_share:
        raise FetchError(f"only {len(kept)} of {len(symbols)} tickers returned data ({share:.1%}); "
                         "this looks like rate limiting, not delistings. Re-run fetch to resume.")
    return DownloadResult(kept=kept, missing=sorted(missing))


# --------------------------------------------------------------------------- yfinance glue
def _yahoo_session(log=print):
    """Pick a curl_cffi TLS profile Yahoo answers (chrome profiles have been seen to time out)."""
    try:
        from curl_cffi import requests as creq
    except ImportError:
        return None
    import yfinance as yf

    for prof in ("safari", "chrome", None):
        try:
            sess = creq.Session(impersonate=prof) if prof else creq.Session()
            df = yf.download("SPY", period="5d", auto_adjust=False, progress=False, threads=False,
                             session=sess)
            if df is not None and len(df):
                log(f"  Yahoo session: {prof or 'default'} TLS profile")
                return sess
        except Exception:  # noqa: BLE001
            continue
    return None


def make_yf_downloader(session=None):
    import yfinance as yf

    def dl(symbols, start, end):
        df = yf.download(list(symbols), start=start, end=end, auto_adjust=False, actions=True,
                         repair=False, threads=False, group_by="ticker", progress=False,
                         session=session)
        out = {}
        if df is None or len(df) == 0:
            return out
        if isinstance(df.columns, pd.MultiIndex):
            lvl0 = set(df.columns.get_level_values(0))
            for s in symbols:
                if s in lvl0:
                    out[s] = df[s]
        elif len(symbols) == 1:
            out[symbols[0]] = df
        return out

    return dl


TLS_PROFILES = ("safari", "chrome", None)


def _session_for(prof):
    """A curl_cffi session with a browser TLS profile; plain requests when prof is None."""
    if prof is None:
        s = requests.Session()
        s.headers["User-Agent"] = USER_AGENT
        return s
    from curl_cffi import requests as creq

    return creq.Session(impersonate=prof)


def http_get(url: str, timeout: float = 60):
    """GET with TLS-profile fallback: some data hosts reset python-requests' TLS handshake."""
    last = None
    for prof in TLS_PROFILES:
        try:
            r = _session_for(prof).get(url, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001 - try the next profile
            last = e
    raise FetchError(f"GET {url} failed with every TLS profile: {last}")


def _get(url: str):
    return http_get(url)


# --------------------------------------------------------------------------- orchestration
def fetch_real(cfg, data_dir: Path, log=print) -> str:
    """Download everything into data/snapshots/_incoming (resumable), then pin it as <YYYYMMDD-hash8>."""
    if cfg.data.snapshot_id:
        raise FetchError(f"snapshot_id is already set ({cfg.data.snapshot_id}); research commands never "
                         "download again. Clear it in the config only if you mean to take a new snapshot.")
    inc = Path(data_dir) / "snapshots" / "_incoming"
    raw = inc / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    urls: dict[str, str] = {}

    log("constituents ...")
    listing = _get(GITHUB_CONTENTS.format(repo=cfg.data.constituents_repo)).json()
    meta = pick_constituents_file(listing)
    cons_bytes = _get(meta["download_url"]).content
    (raw / "constituents.csv").write_bytes(cons_bytes)
    urls["constituents.csv"] = meta["download_url"]
    rows = parse_constituents(pd.read_csv(io.BytesIO(cons_bytes)), start=cfg.universe.start,
                              min_n=480, max_n=510)
    start = pd.Timestamp(cfg.universe.start)
    eff = rows.loc[rows["date"] <= start, "date"].max()
    used = rows[rows["date"] >= eff]
    tickers = sorted({t for ts in used["tickers"] for t in ts})
    symbols = sorted({yahoo_symbol(t) for t in tickers})
    log(f"  {meta['name']} (sha {meta['sha'][:8]}): {len(tickers)} tickers since {eff.date()}")

    session = _yahoo_session(log)
    dl = make_yf_downloader(session)
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    y = cfg.data.yfinance
    log("prices ...")
    res = download_prices(symbols, raw / "prices", start=str(cfg.data.price_start), end=end,
                          downloader=dl, batch_size=y.batch_size, sleep_s=y.sleep_s,
                          max_retries=y.max_retries, log=log)
    pd.DataFrame({"ticker": res.missing, "reason": "no data returned"}).to_csv(
        raw / "missing_tickers.csv", index=False, lineterminator="\n")

    log("index and ETF ...")
    for sym, fname, st in (("^GSPC", "GSPC", cfg.data.index_start), ("SPY", "SPY", cfg.data.price_start)):
        r2 = download_prices([sym], raw / "index_tmp", start=str(st), end=end, downloader=dl, batch_size=1,
                             sleep_s=y.sleep_s, max_retries=y.max_retries, min_kept_share=1.0, log=log)
        assert r2.kept == [sym]
        (raw / "index").mkdir(exist_ok=True)
        shutil.move(str(raw / "index_tmp" / f"{sym}.csv"), str(raw / "index" / f"{fname}.csv"))
    shutil.rmtree(raw / "index_tmp", ignore_errors=True)

    log("DTB3 ...")
    (raw / "dtb3.csv").write_bytes(_get(FRED_DTB3).content)
    urls["dtb3.csv"] = FRED_DTB3
    log("French momentum ...")
    (raw / "F-F_Momentum_Factor_CSV.zip").write_bytes(_get(FRENCH_MOM).content)
    urls["F-F_Momentum_Factor_CSV.zip"] = FRENCH_MOM

    gspc = pd.read_csv(raw / "index" / "GSPC.csv", parse_dates=["Date"])
    data_end = str(gspc["Date"].max().date())
    m = write_snapshot_manifest(inc, urls=urls, data_end=data_end,
                                extra={"constituents_file": meta["name"], "constituents_sha": meta["sha"],
                                       "missing_tickers": len(res.missing), "tickers": len(symbols)})
    sid = snapshot_id_for(pd.Timestamp.today().strftime("%Y-%m-%d"), m["files"])
    final = Path(data_dir) / "snapshots" / sid
    if final.exists():
        raise FetchError(f"snapshot {sid} already exists")
    inc.rename(final)
    write_snapshot_manifest(final, urls=urls, data_end=data_end,
                            extra={"constituents_file": meta["name"], "constituents_sha": meta["sha"],
                                   "missing_tickers": len(res.missing), "tickers": len(symbols),
                                   "snapshot_id": sid})
    shutil.copyfile(final / "raw" / "missing_tickers.csv", Path(data_dir) / "missing_tickers.csv")
    return sid
