"""The synthetic market must contain every special case CLAUDE.md §15 lists, deterministically."""

import pandas as pd

from tests.fixtures.make_synthetic import SPECIAL, make_synthetic


def _px(raw, sym):
    return pd.read_csv(raw / "prices" / f"{sym}.csv", parse_dates=["Date"]).set_index("Date")


def test_fixture_is_deterministic(tmp_path):
    a = make_synthetic(tmp_path / "a")
    b = make_synthetic(tmp_path / "b")
    fa = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    fb = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert fa == fb
    for rel in fa:
        if rel.name == "manifest.json":
            continue
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel


def test_fixture_contains_special_cases(tmp_path):
    snap = make_synthetic(tmp_path)
    raw = snap / "raw"
    cons = pd.read_csv(raw / "constituents.csv")
    all_tickers = set(",".join(cons["tickers"]).split(","))
    assert 75 <= len(all_tickers) <= 85
    assert "BF.B" in all_tickers and (raw / "prices" / "BF-B.csv").exists()

    splt = _px(raw, SPECIAL["split"])
    day = splt.index[splt["Stock Splits"] > 0]
    assert len(day) == 1 and splt.loc[day[0], "Stock Splits"] == 2.0
    raw_ret = splt["Close"].pct_change().loc[day[0]]
    adj_ret = splt["Adj Close"].pct_change().loc[day[0]]
    assert raw_ret < -0.4 and abs(adj_ret) < 0.1

    divd = _px(raw, SPECIAL["dividend"])
    assert (divd["Dividends"] > 0).sum() == 1

    term = _px(raw, SPECIAL["terminated"])
    assert term.index.max() < pd.Timestamp("2018-01-01")

    gap = _px(raw, SPECIAL["gap"])
    bdays = pd.bdate_range(gap.index.min(), gap.index.max())
    assert len(bdays) - len(gap) >= 5 and gap.index.max() > pd.Timestamp("2021-01-01")

    pend = _px(raw, SPECIAL["pending"])
    assert pd.Timestamp("2019-12-13") <= pend.index.max() < pd.Timestamp("2019-12-31")

    assert not (raw / "prices" / f"{SPECIAL['renamed_old']}.csv").exists()
    assert _px(raw, SPECIAL["renamed_new"]).index.min() < pd.Timestamp("2015-01-01")

    reus = _px(raw, SPECIAL["reused"])
    assert reus.index.min() > pd.Timestamp("2018-01-01")

    mopn = _px(raw, SPECIAL["missing_open"])
    assert mopn["Open"].isna().sum() == 1 and mopn["Close"].notna().all()

    assert not (raw / "prices" / f"{SPECIAL['no_data']}.csv").exists()
    for f in ("index/GSPC.csv", "index/SPY.csv", "dtb3.csv", "F-F_Momentum_Factor_CSV.zip"):
        assert (raw / f).exists(), f
    assert (snap.parent.parent / "ticker_map.csv").exists()


def _month_ic(raw):
    closes = {}
    for f in (raw / "prices").glob("S*.csv"):
        px = pd.read_csv(f, parse_dates=["Date"]).set_index("Date")["Adj Close"]
        closes[f.stem] = px
    wide = pd.DataFrame(closes).loc["2016-01-01":"2017-12-31"]
    me = wide.groupby(wide.index.to_period("M")).tail(1)
    r = me.pct_change()
    ics = []
    for k in range(1, len(r) - 1):
        sig, nxt = -r.iloc[k], r.iloc[k + 1]
        ok = sig.notna() & nxt.notna()
        ics.append(sig[ok].rank().corr(nxt[ok].rank()))
    return float(pd.Series(ics).mean())


def test_planted_reversal_only_when_asked(tmp_path):
    plain = make_synthetic(tmp_path / "plain")
    planted = make_synthetic(tmp_path / "planted", planted="reversal")
    assert _month_ic(planted / "raw") > 0.15
    assert _month_ic(plain / "raw") < 0.10
    a = (plain / "raw" / "prices" / "S10.csv").read_bytes()
    b = (planted / "raw" / "prices" / "S10.csv").read_bytes()
    assert a != b
    assert (plain / "raw" / "index" / "GSPC.csv").read_bytes() == (planted / "raw" / "index" / "GSPC.csv").read_bytes()
