"""M1 build tests: canary, adjusted_prices, ticker_map, reuse_guard, price_status, quality, split."""

import json

import numpy as np
import pandas as pd
import pytest

from src.pit import HoldoutSealedError, LookAheadError, Panel
from tests.fixtures.make_synthetic import BADP_DAY, DIV_DAY, PEND_LAST, SPECIAL, SPLIT_DAY, TERM_LAST


def _panel(paths, cfg):
    return Panel.load(paths.processed, holdout_start=cfg.holdout_start)


def _universe(paths):
    return pd.read_parquet(paths.processed / "universe.parquet")


# ---------------------------------------------------------------- canary
def test_canary_pitview_raises_past_as_of(fx_built, fx_cfg):
    p = _panel(fx_built, fx_cfg)
    v = p.view("2017-06-30")
    got = v.get("adj_close")
    assert got.index.max() <= pd.Timestamp("2017-06-30")
    with pytest.raises(LookAheadError):
        v.get("adj_close", as_of="2017-07-03")


def test_canary_holdout_dates_are_sealed(fx_built, fx_cfg):
    p = _panel(fx_built, fx_cfg)
    with pytest.raises(HoldoutSealedError):
        p.view("2020-01-31")
    with pytest.raises(HoldoutSealedError):
        p.realized("adj_close", end="2020-02-03")
    assert p.dates.max() <= fx_cfg.dev_end
    hold = pd.read_parquet(fx_built.holdout_panel)
    hp = Panel.from_long(hold, holdout_start=fx_cfg.holdout_start)
    with pytest.raises(HoldoutSealedError):
        hp.view("2020-03-31")
    assert hp.view("2020-03-31", allow_holdout=True).get("adj_close").index.max() <= pd.Timestamp("2020-03-31")


def test_canary_coverage_report_has_no_holdout_dates(fx_built, fx_cfg):
    cov = pd.read_csv(fx_built.reports / "coverage_report.csv", parse_dates=["date"])
    assert cov["date"].max() < fx_cfg.holdout_start
    html = (fx_built.reports / "coverage_report.html").read_text(encoding="utf-8")
    for year in ("2020", "2021"):
        assert f"{year}-" not in html


def test_holdout_split_records_only_hash_and_rows(fx_built, fx_cfg):
    dev = pd.read_parquet(fx_built.processed / "panel_dev.parquet")
    hold = pd.read_parquet(fx_built.holdout_panel)
    assert dev["date"].max() <= fx_cfg.dev_end
    assert hold["date"].min() >= fx_cfg.holdout_start
    bm = json.loads((fx_built.processed / "build_manifest.json").read_text(encoding="utf-8"))
    assert set(bm["holdout"]) == {"sha256", "rows"}
    assert bm["holdout"]["rows"] == len(hold)
    cal = pd.read_parquet(fx_built.processed / "calendar.parquet")
    assert cal["date"].max() <= fx_cfg.dev_end


# ---------------------------------------------------------------- adjusted prices
def test_adjusted_returns_match_adj_close_across_split_and_dividend(fx_built, fx_cfg):
    p = _panel(fx_built, fx_cfg)
    raw = fx_built.snapshots / "fixture" / "raw" / "prices"
    for sym, day in ((SPECIAL["split"], SPLIT_DAY), (SPECIAL["dividend"], DIV_DAY)):
        y = pd.read_csv(raw / f"{sym}.csv", parse_dates=["Date"]).set_index("Date")
        adj = p.realized("adj_close", end="2019-12-31")[sym].dropna()
        np.testing.assert_allclose(adj.pct_change().dropna().values,
                                   y["Adj Close"].loc[: "2019-12-31"].pct_change().dropna().values, rtol=1e-9)
        ao = p.realized("adj_open", end="2019-12-31")[sym]
        r_open = ao.loc[day] / ao.shift(1).loc[day] - 1
        assert abs(r_open) < 0.1, (sym, r_open)
        rc = p.realized("close", end="2019-12-31")[sym]
        if sym == SPECIAL["split"]:
            assert rc.loc[day] / rc.shift(1).loc[day] - 1 < -0.4  # raw close does jump


# ---------------------------------------------------------------- ticker map & reuse
def test_ticker_map_rename_keeps_history(fx_built, fx_cfg):
    u = _universe(fx_built)
    at = u[u["date"] == pd.Timestamp("2016-06-30")].set_index("id")
    assert SPECIAL["renamed_new"] in at.index          # OLDN's membership maps to NEWN
    assert SPECIAL["renamed_old"] not in at.index
    assert bool(at.loc[SPECIAL["renamed_new"], "priced"])
    cands = pd.read_csv(fx_built.data / "ticker_map_candidates.csv")
    pairs = set(zip(cands["old"], cands["new"], strict=True))
    assert (SPECIAL["renamed_old"], SPECIAL["renamed_new"]) in pairs
    assert (SPECIAL["no_data"], SPECIAL["pending"]) in pairs  # a false candidate the human rejects


def test_reuse_guard_marks_reused_ticker_days_missing(fx_built, fx_cfg):
    u = _universe(fx_built)
    early = u[(u["date"] == pd.Timestamp("2016-03-31")) & (u["id"] == SPECIAL["reused"])]
    assert len(early) == 1
    assert not bool(early["priced"].iloc[0])
    assert early["missing_reason"].iloc[0] == "ticker_reuse"
    late = u[(u["date"] == pd.Timestamp("2018-06-29")) & (u["id"] == SPECIAL["reused"])]
    assert bool(late["priced"].iloc[0])


def test_no_data_ticker_is_missing_with_reason(fx_built):
    u = _universe(fx_built)
    row = u[(u["date"] == pd.Timestamp("2016-01-29")) & (u["id"] == SPECIAL["dotted"].replace(".", "-"))]
    assert bool(row["priced"].iloc[0])  # BF.B -> BF-B has data
    gone = u[u["id"] == SPECIAL["no_data"]]
    assert gone.empty or (gone["missing_reason"] == "no_yahoo_data").all()


# ---------------------------------------------------------------- price status
def test_price_status_terminated_gap_pending(fx_built, fx_cfg):
    st = pd.read_parquet(fx_built.processed / "price_status.parquet").set_index("id")
    t = st.loc[SPECIAL["terminated"]]
    assert t["status"] == "terminated"
    assert t["last_date"] == pd.Timestamp(TERM_LAST)
    assert t["exit_date"] > pd.Timestamp(TERM_LAST)
    assert st.loc[SPECIAL["gap"], "status"] == "active"
    assert st.loc[SPECIAL["gap"], "n_gap_days"] >= 5
    assert st.loc[SPECIAL["pending"], "status"] == "pending"
    assert st.loc[SPECIAL["pending"], "last_date"] == pd.Timestamp(PEND_LAST)
    assert st.loc["S10", "status"] == "active"


# ---------------------------------------------------------------- quality & overrides
def test_quality_flags_and_override(fx_built, fx_cfg):
    q = pd.read_csv(fx_built.data / "data_quality.csv", parse_dates=["date"])
    zv = q[(q["id"] == SPECIAL["zero_volume"]) & (q["flag"] == "zero_volume_gt5d")]
    assert len(zv) == 1
    bp = q[(q["id"] == SPECIAL["bad_tick"]) & (q["flag"] == "price_le_0")]
    assert len(bp) == 1 and bool(bp["overridden"].iloc[0])
    split_flag = q[(q["id"] == SPECIAL["split"]) & (q["flag"] == "abs_ret_gt_50_no_split")]
    assert split_flag.empty
    p = _panel(fx_built, fx_cfg)
    assert np.isnan(p.realized("adj_close", end="2019-12-31").loc[BADP_DAY, SPECIAL["bad_tick"]])


def test_unconfirmed_rename_counts_as_missing(tmp_path, fx_cfg):
    from src.data.build_panel import build
    from src.paths import REPO, Paths
    from tests.fixtures.make_synthetic import make_synthetic

    make_synthetic(tmp_path, seed=fx_cfg.seed)
    (tmp_path / "data" / "ticker_map.csv").unlink()  # the human has not confirmed anything
    paths = Paths(repo=REPO, root=tmp_path, fixture=True)
    build(fx_cfg, paths, snapshot_id="fixture", log=lambda *_: None)
    u = pd.read_parquet(paths.processed / "universe.parquet")
    at = u[u["date"] == pd.Timestamp("2016-06-30")].set_index("id")
    assert at.loc[SPECIAL["renamed_old"], "missing_reason"] == "no_yahoo_data"
    assert not bool(at.loc[SPECIAL["renamed_old"], "priced"])
    assert SPECIAL["renamed_new"] not in at.index


def test_other_security_series_is_flagged_and_suggested(fx_built):
    q = pd.read_csv(fx_built.data / "data_quality.csv")
    flagged = set(q.loc[q["flag"] == "low_dollar_volume", "id"])
    assert SPECIAL["other_security"] in flagged
    assert len(flagged) <= 3  # normal fixture stocks are not flagged
    sug = pd.read_csv(fx_built.data / "overrides_suggested.csv")
    row = sug[sug["id"] == SPECIAL["other_security"]].iloc[0]
    assert row["field"] == "exclude" and str(row["value"]).lower() == "true" and row["reason"]
    html = (fx_built.reports / "coverage_report.html").read_text(encoding="utf-8")
    assert "Suspect series" in html and SPECIAL["other_security"] in html
    # flagged, not silently fixed: still priced until the human excludes it
    u = pd.read_parquet(fx_built.processed / "universe.parquet")
    assert u.loc[u["id"] == SPECIAL["other_security"], "priced"].any()


def test_exclude_override_drops_the_series(tmp_path, fx_cfg):
    from src.data.build_panel import build
    from src.paths import REPO, Paths
    from tests.fixtures.make_synthetic import make_synthetic

    make_synthetic(tmp_path, seed=fx_cfg.seed)
    ov = tmp_path / "data" / "overrides.csv"
    with ov.open("a", encoding="utf-8", newline="") as fh:
        fh.write(f"{SPECIAL['other_security']},all,exclude,true,human checked: different company\n")
    paths = Paths(repo=REPO, root=tmp_path, fixture=True)
    build(fx_cfg, paths, snapshot_id="fixture", log=lambda *_: None)
    u = pd.read_parquet(paths.processed / "universe.parquet")
    rows = u[u["id"] == SPECIAL["other_security"]]
    assert len(rows) and not rows["priced"].any() and (rows["missing_reason"] == "override_excluded").all()
    panel = pd.read_parquet(paths.processed / "panel_dev.parquet")
    assert SPECIAL["other_security"] not in set(panel["id"])


def test_adj_high_low_bracket_close(fx_built, fx_cfg):
    dev = pd.read_parquet(fx_built.processed / "panel_dev.parquet")
    assert {"adj_high", "adj_low"} <= set(dev.columns)
    s = dev[dev["id"].str.match(r"^S\d\d$")].dropna(subset=["adj_close", "adj_high", "adj_low"])
    assert len(s) > 1000
    assert (s["adj_low"] <= s["adj_close"] * (1 + 1e-12)).all()
    assert (s["adj_close"] <= s["adj_high"] * (1 + 1e-12)).all()
    sp = dev[dev["id"] == SPECIAL["split"]].set_index("date")
    assert (sp["adj_high"] / sp["adj_close"]).loc[SPLIT_DAY] < 1.1  # adjusted across the split
