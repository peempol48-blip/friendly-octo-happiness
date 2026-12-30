"""Data checks that compare fields with each other (QUESTIONS R29): open against close scale, wrong-company
series, reused tickers priced inside a membership spell, spin-offs adjusted twice. They only propose; the human
copies rows to data/overrides.csv. Every rejection is paired with an acceptance just across the line."""

import numpy as np
import pandas as pd
import pytest

from src.data.checks import (
    check_flags,
    load_identity,
    open_scale_days,
    propose_fixes,
    reused_spells,
    split_dividend_events,
)

NO_IDENTITY = pd.DataFrame(columns=["id", "action", "until", "target", "evidence"])


def _days(n, start="2005-01-03"):
    return pd.bdate_range(start, periods=n)


def _series(i, close, *, open_=None, volume=1e6, days=None):
    close = np.asarray(close, dtype=float)
    d = _days(len(close)) if days is None else days
    return pd.DataFrame({"date": d, "id": i, "open": close if open_ is None else np.asarray(open_, float),
                         "close": close, "adj_close": close.copy(), "volume": volume, "dividends": 0.0, "splits": 0.0})


def _members(panel, ids=None, reason=None):
    """Month-end membership of every id of the panel; `reason` maps (id, date) -> missing_reason."""
    d = pd.Series(sorted(panel["date"].unique()))
    ends = d.groupby(d.dt.to_period("M")).max()
    rows = [{"date": t, "id": i, "raw_ticker": i, "missing_reason": (reason or {}).get((i, t), "")}
            for t in ends for i in (ids or sorted(panel["id"].unique()))]
    u = pd.DataFrame(rows)
    return u.assign(priced=u["missing_reason"] == "")


# ------------------------------------------------------------------ 1. open on another scale than close
def test_open_on_another_scale_is_found_only_on_the_bad_days():
    close = pd.Series([40.0, 40.0, 36.8, 36.8, 40.0], index=_days(5))
    open_ = pd.Series([40.0, 320.0, 294.4, 36.8, 320.0], index=close.index)
    assert open_scale_days(open_, close).tolist() == [False, True, True, False, True]


def test_a_real_gap_is_not_a_scale_error():
    # a crash (open near the low close, far from yesterday) and a slide after a normal open: one side agrees
    close = pd.Series([12.0, 4.0, 2.0, 2.1], index=_days(4))
    open_ = pd.Series([12.0, 4.5, 3.9, 2.0], index=close.index)
    assert not open_scale_days(open_, close).any()
    open_.iloc[1] = 96.0                                      # the same day with an 8x open is one
    assert open_scale_days(open_, close).tolist() == [False, True, False, False]


# ------------------------------------------------------------------ 4. spin-off entered twice
def _event(ratio, dividend, price_ret, adj_ret):
    p = _series("AAA", [100.0] * 10 + [100.0 * (1 + price_ret)] * 40)
    p.loc[p.index[:10], "adj_close"] = 100.0 * (1 + price_ret) / (1 + adj_ret)
    p.loc[p.index[10], ["splits", "dividends"]] = [ratio, dividend]
    return p


def test_spin_off_adjusted_as_split_and_as_dividend_is_double_counted():
    p = _event(1.25, 21.0, 0.03, 0.30)                        # 1 - 1/1.25 = 20% of value, dividend 21%
    p.loc[p.index[10], "splits"] = 1.2531                     # a value ratio, not a share ratio
    e = split_dividend_events(p, _members(p))
    assert len(e) == 1 and bool(e["double_counted"].iloc[0])
    assert e["price_return"].iloc[0] == pytest.approx(0.03) and e["adj_return"].iloc[0] == pytest.approx(0.30)


def test_a_share_split_with_a_large_dividend_is_listed_but_not_called_double_counted():
    p = _event(0.5, 26.0, -0.50, -0.33)
    e = split_dividend_events(p, _members(p))
    assert len(e) == 1 and not bool(e["double_counted"].iloc[0])


def test_ordinary_split_dividend_and_corrected_days_are_not_events():
    small = _event(2.0, 0.5, 0.01, 0.015)                     # split with an ordinary dividend
    alone = _event(0.0, 25.0, -0.24, 0.01)                    # spin-off entered once, as a dividend
    fixed = _event(1.2531, 21.0, 0.03, 0.03)                  # adjusted return already equals the price return
    for p in (small, alone, fixed):
        assert split_dividend_events(p, _members(p)).empty
    bad = _event(1.2531, 21.0, 0.03, 0.30)
    outside = _members(bad).assign(priced=False)              # not a priced member that month
    assert split_dividend_events(bad, outside).empty and len(split_dividend_events(bad, _members(bad))) == 1


# ------------------------------------------------------------------ 3. reused ticker priced in the same spell
def _universe(rows):
    u = pd.DataFrame(rows, columns=["date", "id", "missing_reason"])
    u["date"] = pd.to_datetime(u["date"])
    return u.assign(raw_ticker=u["id"], priced=u["missing_reason"] == "")


def test_reused_ticker_priced_later_in_the_same_spell_is_found():
    all_months = [(d, "KEEP", "") for d in ("2005-01-31", "2005-02-28", "2005-03-31", "2005-04-29", "2005-05-31")]
    u = _universe(all_months + [("2005-01-31", "REU", "ticker_reuse"), ("2005-02-28", "REU", ""),
                                ("2005-03-31", "REU", "")])
    s = reused_spells(u)
    assert s["id"].tolist() == ["REU"] and s["priced_months"].iloc[0] == 2
    assert s["priced_from"].iloc[0] == pd.Timestamp("2005-02-28")
    assert s["last_member_date"].iloc[0] == pd.Timestamp("2005-03-31")


def test_a_new_member_under_the_same_ticker_after_a_gap_is_legitimate():
    all_months = [(d, "KEEP", "") for d in ("2005-01-31", "2005-02-28", "2005-03-31", "2005-04-29", "2005-05-31")]
    u = _universe(all_months + [("2005-01-31", "NEW", "ticker_reuse"), ("2005-04-29", "NEW", ""),
                                ("2005-05-31", "NEW", ""), ("2005-04-29", "LATE", "late_history"),
                                ("2005-05-31", "LATE", "")])
    assert reused_spells(u).empty


# ------------------------------------------------------------------ 2. identity notes (kept by the human)
def test_identity_notes_are_validated(tmp_path):
    p = tmp_path / "identity_notes.csv"
    head = "id,action,until,target,evidence\n"
    p.write_text(head + "CB,exclude_until,2010-07-14,,old company\nBBT,map_to,,TFC,renamed\nT,keep,,,same company\n",
                 encoding="utf-8")
    n = load_identity(p)
    assert n["action"].tolist() == ["exclude_until", "map_to", "keep"]
    assert n["until"].iloc[0] == pd.Timestamp("2010-07-14")
    assert load_identity(tmp_path / "absent.csv").empty
    for bad in ("CB,exclude_until,,,no date\n", "BBT,map_to,,,no target\n", "CB,review_until,,,no date\n",
                "X,delete,,,unknown action\n",
                "T,keep,,,\n"):
        p.write_text(head + bad, encoding="utf-8")
        with pytest.raises(ValueError):
            load_identity(p)


# ------------------------------------------------------------------ proposals
def _market():
    n = 260
    good = _series("GOOD", np.linspace(50, 60, n))
    thin = _series("THIN", np.full(n, 10.0), volume=100.0)                      # $1,000 a day
    mid = _series("MID", np.full(n, 10.0), volume=2e5)                          # $2M a day: maybe real
    scale = _series("SCAL", np.full(n, 40.0), open_=[40.0, 320.0] * (n // 2), volume=1e6)
    spin = _series("SPIN", np.full(n, 100.0))
    spin.loc[spin.index[:100], "adj_close"] = 100.0 / 1.25
    spin.loc[spin.index[100], ["splits", "dividends"]] = [1.2531, 21.0]
    old = _series("OLD", np.full(n, 30.0))
    p = pd.concat([good, thin, mid, scale, spin, old], ignore_index=True)
    return p, _members(p)


def test_proposals_cover_each_defect_once_and_leave_good_names_alone():
    p, u = _market()
    notes = pd.DataFrame([["OLD", "exclude_until", pd.Timestamp("2005-06-30"), "", "other company"],
                          ["GOOD", "keep", pd.NaT, "", "checked"]], columns=NO_IDENTITY.columns)
    out = propose_fixes(p, u, notes, p["date"].max()).set_index("id")
    assert "GOOD" not in out.index and out.index.is_unique
    assert out.loc["THIN", ["status", "field", "value"]].tolist() == ["propose", "exclude", "true"]
    assert out.loc["MID", ["status", "field"]].tolist() == ["review", "exclude"]
    assert out.loc["SCAL", ["status", "check", "field"]].tolist() == ["propose", "open_scale", "exclude"]
    spin = out.loc["SPIN"]
    assert (spin["status"], spin["field"]) == ("propose", "event_return") and float(spin["value"]) == 0.0
    assert out.loc["OLD", ["field", "date"]].tolist() == ["exclude_until", "2005-06-30"]
    assert (out["reason"].str.len() > 0).all()


def test_a_rename_note_replaces_the_exclusion_and_an_ambiguous_event_has_no_value():
    p, u = _market()
    p.loc[(p["id"] == "SPIN") & (p["splits"] > 0), "splits"] = 0.25
    notes = pd.DataFrame([["THIN", "map_to", pd.NaT, "THNK", "renamed"]], columns=NO_IDENTITY.columns)
    out = propose_fixes(p, u, notes, p["date"].max()).set_index("id")
    assert out.loc["THIN", ["field", "value"]].tolist() == ["ticker_map", "THNK"]
    assert out.loc["SPIN", ["status", "field", "value"]].tolist() == ["review", "event_return", ""]


def test_a_renamed_member_without_prices_is_proposed_only_while_it_can_help():
    p, u = _market()
    gone = u[u["id"] == "GOOD"].assign(id="OLDN", priced=False, missing_reason="no_yahoo_data")
    u = pd.concat([u[u["id"] != "GOOD"], gone])                    # member under the old ticker, prices under GOOD
    notes = pd.DataFrame([["OLDN", "map_to", pd.NaT, "GOOD", "renamed"], ["OLDN2", "map_to", pd.NaT, "GOOD", "x"],
                          ["OLDN3", "map_to", pd.NaT, "NOPE", "x"]], columns=NO_IDENTITY.columns)
    u = pd.concat([u, gone.assign(id="OLDN3")])
    out = propose_fixes(p, u, notes, p["date"].max())
    got = out[out["field"] == "ticker_map"]
    assert got[["status", "id", "value"]].to_numpy().tolist() == [["propose", "OLDN", "GOOD"]]
    mapped = u.assign(id=u["id"].replace({"OLDN": "GOOD"}))        # after the human confirmed it and `build` ran
    assert "ticker_map" not in set(propose_fixes(p, mapped, notes, p["date"].max())["field"])


def test_a_review_until_note_is_left_to_the_human():
    p, u = _market()
    notes = pd.DataFrame([["OLD", "review_until", pd.Timestamp("2005-06-30"), "", "mostly the member's prices"]],
                         columns=NO_IDENTITY.columns)
    old = propose_fixes(p, u, notes, p["date"].max()).set_index("id").loc["OLD"]
    assert old[["status", "field", "date"]].tolist() == ["review", "exclude_until", "2005-06-30"]


def test_only_a_note_may_carry_a_date_after_the_development_period():
    p, u = _market()
    note = pd.DataFrame([["OLD", "exclude_until", pd.Timestamp("2020-03-02"), "", "public index change"]],
                        columns=NO_IDENTITY.columns)
    assert propose_fixes(p, u, note, p["date"].max()).set_index("id").loc["OLD", "date"] == "2020-03-02"
    with pytest.raises(ValueError, match="development period"):
        propose_fixes(p, u, NO_IDENTITY, pd.Timestamp("2005-02-01"))       # the SPIN event is later than this


def test_an_event_the_human_already_set_is_not_listed_again():
    p, u = _market()
    p.loc[(p["id"] == "SPIN") & (p["splits"] > 0), "splits"] = 0.25
    day = p.loc[(p["id"] == "SPIN") & (p["splits"] > 0), "date"].iloc[0]
    assert "SPIN" in set(propose_fixes(p, u, NO_IDENTITY, p["date"].max())["id"])
    assert "SPIN" not in set(propose_fixes(p, u, NO_IDENTITY, p["date"].max(), decided={("SPIN", day)})["id"])


def test_reuse_proposal_cuts_the_spell_and_says_when_it_reaches_the_end():
    p = pd.concat([_series("GOOD", np.full(120, 50.0)), _series("REU", np.full(120, 20.0))], ignore_index=True)
    ends = sorted(_members(p)["date"].unique())
    u = _members(p, reason={("REU", ends[0]): "ticker_reuse"})
    out = propose_fixes(p, u, NO_IDENTITY, p["date"].max())
    assert out[["id", "field", "date"]].values.tolist() == [["REU", "exclude_until", str(ends[-1].date())]]
    assert "last development month" in out["reason"].iloc[0]
    u2 = u[~((u["id"] == "REU") & (u["date"] == ends[-1]))]      # left the index earlier: nothing left open
    assert "last development month" not in propose_fixes(p, u2, NO_IDENTITY, p["date"].max())["reason"].iloc[0]


def test_flags_for_the_quality_file():
    p, u = _market()
    flags = {(f["id"], f["flag"]): f["value"] for f in check_flags(p, u)}
    assert flags[("SCAL", "open_scale_mismatch")] == 130.0
    assert flags[("SPIN", "split_and_dividend_same_day")] == pytest.approx(0.25)
    assert not [k for k in flags if k[0] in ("GOOD", "OLD", "THIN")]


# ------------------------------------------------------------------ the two new override fields, through build
def _build_with(tmp_path, fx_cfg, rows):
    from src.data.build_panel import build
    from src.paths import REPO, Paths
    from tests.fixtures.make_synthetic import make_synthetic

    make_synthetic(tmp_path, seed=fx_cfg.seed)
    with (tmp_path / "data" / "overrides.csv").open("a", encoding="utf-8", newline="") as fh:
        fh.write(rows)
    paths = Paths(repo=REPO, root=tmp_path, fixture=True)
    build(fx_cfg, paths, snapshot_id="fixture", log=lambda *_: None)
    return paths, pd.read_parquet(paths.processed / "panel_dev.parquet"), \
        pd.read_parquet(paths.processed / "universe.parquet")


def test_exclude_until_and_event_return_overrides(tmp_path, fx_cfg, fx_built):
    day = "2017-06-15"
    _, panel, uni = _build_with(tmp_path, fx_cfg, "S10,2017-03-31,exclude_until,true,other company before\n"
                                                  f"S11,{day},event_return,0.05,spin-off counted twice\n")
    s10 = panel[panel["id"] == "S10"]
    assert s10["date"].min() == pd.Timestamp("2017-04-03")
    m = uni[uni["id"] == "S10"].set_index("date")
    cut = m.index <= pd.Timestamp("2017-03-31")
    assert cut.any() and (m.loc[cut, "missing_reason"] == "override_excluded").all() and m.loc[~cut, "priced"].any()

    old = pd.read_parquet(fx_built.processed / "panel_dev.parquet")
    a, b = (x[x["id"] == "S11"].set_index("date") for x in (panel, old))
    ra, rb = a["adj_close"].pct_change(), b["adj_close"].pct_change()
    assert ra.loc[day] == pytest.approx(0.05, abs=1e-12)
    np.testing.assert_allclose(ra.drop(pd.Timestamp(day)).dropna(), rb.drop(pd.Timestamp(day)).dropna(), rtol=1e-9)
    np.testing.assert_allclose(a.loc[day:, "adj_close"], b.loc[day:, "adj_close"], rtol=0)     # later prices unchanged
    np.testing.assert_allclose(a["adj_open"] / a["adj_close"], b["adj_open"] / b["adj_close"], rtol=1e-9)


@pytest.mark.parametrize("row", ["S11,2017-06-15,event_return,,no value\n", "S11,2017-06-15,event_return,-1,wiped out\n",
                                 "S10,,exclude_until,true,no date\n", "S11,1990-01-02,event_return,0.01,no such day\n"])
def test_unusable_override_rows_are_refused(tmp_path, fx_cfg, row):
    from src.data.build_panel import BuildError

    with pytest.raises(BuildError, match="S1[01]|valid date"):
        _build_with(tmp_path, fx_cfg, row)


# ------------------------------------------------------------------ CLI
def test_datacheck_writes_proposals_and_touches_nothing_else(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app
    from src.manifest import sha256_file

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(tmp_path))
    runner = CliRunner()
    assert runner.invoke(app, ["fetch", "--fixture"]).exit_code == 0
    r = runner.invoke(app, ["datacheck", "--fixture"])
    assert r.exit_code != 0 and "build" in r.output              # needs a built panel
    assert runner.invoke(app, ["build", "--fixture"]).exit_code == 0
    out = tmp_path / "data" / "data_fixes_proposed.csv"
    before = {p: sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    r = runner.invoke(app, ["datacheck", "--fixture"])
    assert r.exit_code == 0, r.output
    man = tmp_path / "reports" / "manifests" / "datacheck.json"          # §16: every command writes its manifest
    assert man.exists()
    after = {p: sha256_file(p) for p in tmp_path.rglob("*") if p.is_file() and p not in (out, man)}
    assert after == before
    got = pd.read_csv(out)
    assert "S50" in set(got.loc[got["field"] == "exclude", "id"]) and "overrides.csv" in r.output
