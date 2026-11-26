"""Offline tests of the real-data fetch logic (network calls are injected)."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data.fetch import (
    FetchError,
    download_prices,
    parse_constituents,
    parse_dtb3,
    parse_french_mom,
    pick_constituents_file,
    yahoo_symbol,
)


def test_pick_constituents_file_prefers_updated():
    listing = [
        {"name": "README.md", "type": "file"},
        {"name": "S&P 500 Historical Components & Changes(01-01-2025).csv", "type": "file", "sha": "a"},
        {"name": "S&P 500 Historical Components & Changes(11-01-2026) Updated.csv", "type": "file", "sha": "b"},
    ]
    assert pick_constituents_file(listing)["sha"] == "b"
    with pytest.raises(FetchError):
        pick_constituents_file([{"name": "README.md", "type": "file"}])


def test_parse_constituents_counts_are_asserted():
    good = ",".join(f"T{i}" for i in range(500))
    bad = ",".join(f"T{i}" for i in range(300))
    df = pd.DataFrame({"date": ["1999-01-04", "2001-01-02", "2002-01-02"],
                       "tickers": [bad, good, good + ",BRK.B"]})
    rows = parse_constituents(df, start="2001-01-01", min_n=480, max_n=510)
    assert list(rows["date"].dt.strftime("%Y-%m-%d")) == ["1999-01-04", "2001-01-02", "2002-01-02"]
    assert "BRK.B" in rows["tickers"].iloc[-1]
    df2 = pd.DataFrame({"date": ["2001-01-02"], "tickers": [bad]})
    with pytest.raises(FetchError):
        parse_constituents(df2, start="2001-01-01", min_n=480, max_n=510)


def test_yahoo_symbol_maps_dots():
    assert yahoo_symbol("BRK.B") == "BRK-B"
    assert yahoo_symbol(" MSFT ") == "MSFT"


def test_parse_dtb3_dot_is_nan_ffill_and_percent():
    text = "observation_date,DTB3\n2020-01-02,1.50\n2020-01-03,.\n2020-01-06,1.60\n"
    s = parse_dtb3(text)
    assert s.loc["2020-01-03"] == pytest.approx(0.015)
    assert s.loc["2020-01-06"] == pytest.approx(0.016)
    old = "DATE,DTB3\n2020-01-02,2.00\n"
    assert parse_dtb3(old).iloc[0] == pytest.approx(0.02)


def test_parse_french_monthly_block_only():
    lines = ["header text", "", ",Mom   ", "202001,   1.50", "202002,  -2.00", "",
             " Annual Factors: January-December ", ",Mom", "2020,  10.00"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F-F_Momentum_Factor.CSV", "\r\n".join(lines))
    s = parse_french_mom(buf.getvalue())
    assert list(s.index.astype(str)) == ["2020-01", "2020-02"]
    assert s.iloc[0] == pytest.approx(0.015) and s.iloc[1] == pytest.approx(-0.02)


def _frame(n=30):
    idx = pd.bdate_range("2020-01-01", periods=n)
    c = np.linspace(10, 11, n)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Adj Close": c,
                         "Volume": 1e6, "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)


class FakeYahoo:
    """Batch calls fail for any batch containing FLAKY; single calls succeed except DEAD."""

    def __init__(self):
        self.calls = []

    def __call__(self, symbols, start, end):
        self.calls.append(list(symbols))
        if len(symbols) > 1 and "FLAKY" in symbols:
            raise RuntimeError("rate limited")
        return {s: _frame() for s in symbols if s != "DEAD"}


def test_download_prices_retries_per_ticker_and_records_missing(tmp_path):
    fake = FakeYahoo()
    res = download_prices(["AAA", "FLAKY", "BBB", "DEAD"], tmp_path, start="2020-01-01", end="2020-03-01",
                          downloader=fake, batch_size=2, sleep_s=0, max_retries=2, min_kept_share=0.5)
    assert sorted(res.kept) == ["AAA", "BBB", "FLAKY"]
    assert res.missing == ["DEAD"]
    assert (tmp_path / "FLAKY.csv").exists() and not (tmp_path / "DEAD.csv").exists()
    assert ["FLAKY"] in fake.calls  # per-ticker retry happened
    # resume: cached tickers are not requested again
    fake2 = FakeYahoo()
    download_prices(["AAA", "BBB"], tmp_path, start="2020-01-01", end="2020-03-01", downloader=fake2,
                    batch_size=2, sleep_s=0, max_retries=1, min_kept_share=0.5)
    assert fake2.calls == []


def test_download_prices_refuses_a_mostly_empty_result(tmp_path):
    def dead(symbols, start, end):
        return {}

    with pytest.raises(FetchError):
        download_prices([f"T{i}" for i in range(10)], tmp_path, start="2020-01-01", end="2020-03-01",
                        downloader=dead, batch_size=5, sleep_s=0, max_retries=1, min_kept_share=0.5)


def test_http_get_falls_back_across_tls_profiles(monkeypatch):
    import src.data.fetch as f

    tried = []

    class Resp:
        status_code = 200
        content = b"ok"

        def raise_for_status(self):
            return None

    class Sess:
        def __init__(self, prof):
            self.prof = prof

        def get(self, url, timeout):
            tried.append(self.prof)
            if self.prof != "chrome":
                raise ConnectionError("reset by server")
            return Resp()

    monkeypatch.setattr(f, "_session_for", lambda prof: Sess(prof))
    assert f.http_get("https://example.test/x").content == b"ok"
    assert tried[:2] == ["safari", "chrome"]
