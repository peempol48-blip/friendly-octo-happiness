"""Ticker-map suggestions: group the rename candidates for the human; never write ticker_map.csv."""

import pandas as pd

from src.data.tickermap import suggest


def test_groups_on_a_hand_built_table():
    c = pd.DataFrame([
        {"date": "2005-03-01", "old": "AAA", "new": "BBB", "new_has_data": True, "new_first_date": "1999-01-04",
         "new_history_before_date": True},                      # alone on its date, history before: one_to_one
        {"date": "2006-06-01", "old": "CCC", "new": "DDD", "new_has_data": True, "new_first_date": "1999-01-04",
         "new_history_before_date": True},                      # two rows that day: many
        {"date": "2006-06-01", "old": "CCC", "new": "EEE", "new_has_data": True, "new_first_date": "2006-06-01",
         "new_history_before_date": False},                     # history starts at the change: no_gain
        {"date": "2007-01-02", "old": "FFF", "new": "GGG", "new_has_data": False, "new_first_date": "",
         "new_history_before_date": False},                     # no data for the new ticker: no_gain
    ])
    out = suggest(c)
    assert list(out.columns) == [*c.columns, "group"] and len(out) == 4
    assert list(out["group"]) == ["one_to_one", "many", "no_gain", "no_gain"]         # sorted by usefulness
    assert dict(zip(out["new"], out["group"], strict=True)) == {"BBB": "one_to_one", "DDD": "many", "EEE": "no_gain",
                                                               "GGG": "no_gain"}
    assert suggest(c.iloc[0:0])["group"].tolist() == []


def test_cli_never_writes_ticker_map_csv(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(tmp_path))
    runner = CliRunner()
    assert runner.invoke(app, ["fetch", "--fixture"]).exit_code == 0
    assert runner.invoke(app, ["build", "--fixture"]).exit_code == 0
    confirmed = tmp_path / "data" / "ticker_map.csv"
    confirmed.write_text("old,new,date,note\n", encoding="utf-8")
    r = runner.invoke(app, ["tickermap", "suggest", "--fixture"])
    assert r.exit_code == 0, r.output
    out = pd.read_csv(tmp_path / "data" / "ticker_map_suggested.csv")
    cands = pd.read_csv(tmp_path / "data" / "ticker_map_candidates.csv")
    assert len(out) == len(cands) and set(out["group"]) <= {"one_to_one", "many", "no_gain"}
    assert confirmed.read_text(encoding="utf-8") == "old,new,date,note\n" and "ticker_map.csv" in r.output
