"""The confirmed data fixes, the built data and everything made from it stay consistent with each other."""

import json
import shutil
from dataclasses import replace

import pandas as pd
import pytest
from typer.testing import CliRunner

from run_lab import app
from src.data.build_panel import BuildError, build, load_overrides, load_ticker_map
from src.engine import EngineError, load_dev_data

QUIET = lambda *_: None  # noqa: E731


@pytest.fixture
def root(fx_built, tmp_path, monkeypatch):
    """A private copy of the built fixture market (no runs), also used by the CLI."""
    dst = tmp_path / "root"
    for sub in ("data", "holdout", "reports"):
        if (fx_built.root / sub).exists():
            shutil.copytree(fx_built.root / sub, dst / sub)
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(dst))
    return replace(fx_built, root=dst)


def _cli(*args):
    return CliRunner().invoke(app, [*args, "--fixture"])


# ------------------------------------------------------------------ confirming fixes
PROPOSED = ("status,check,id,date,field,value,priced_member_months,reason\n"
            "propose,split_and_dividend,S11,2017-06-15,event_return,0.05,0,counted twice\n"
            "propose,identity,OLDX,,ticker_map,NEWX,0,renamed\n"
            "review,split_and_dividend,S12,2017-06-15,event_return,0.01,0,undecided\n")


def test_accepting_proposals_appends_and_never_drops_a_confirmed_row(root):
    from src.data.checks import accept_proposals

    ov, tm = root.data / "overrides.csv", root.data / "ticker_map.csv"
    before_ov, before_map = load_overrides(ov), load_ticker_map(tm)
    assert len(before_ov) and before_map
    prop = root.data / "data_fixes_proposed.csv"
    prop.write_text(PROPOSED, encoding="utf-8")
    assert accept_proposals(prop, ov, tm) == (1, 1)
    after = load_overrides(ov)
    pd.testing.assert_frame_equal(after.iloc[: len(before_ov)], before_ov)
    assert after.iloc[-1][["id", "field", "value"]].tolist() == ["S11", "event_return", "0.05"]
    assert "S12" not in set(after["id"])                                    # review rows stay with the human
    assert load_ticker_map(tm) == {**before_map, "OLDX": "NEWX"}
    assert accept_proposals(prop, ov, tm) == (0, 0) and len(load_overrides(ov)) == len(after)
    prop.write_text(PROPOSED.replace("0.05", "0.07"), encoding="utf-8")
    with pytest.raises(ValueError, match="S11"):                            # another value is already confirmed
        accept_proposals(prop, ov, tm)
    assert len(load_overrides(ov)) == len(after)


def test_accepting_refuses_two_answers_for_one_ticker_and_an_empty_file(root):
    from src.data.checks import accept_proposals

    ov, tm = root.data / "overrides.csv", root.data / "ticker_map.csv"
    before = [f.read_bytes() for f in (ov, tm)]
    prop = root.data / "data_fixes_proposed.csv"
    prop.write_text(PROPOSED + "propose,identity,OLDX,,ticker_map,OTHER,0,renamed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OLDX"):
        accept_proposals(prop, ov, tm)
    prop.write_bytes(b"")
    with pytest.raises(ValueError, match="data_fixes_proposed.csv.*empty"):
        accept_proposals(prop, ov, tm)
    assert [f.read_bytes() for f in (ov, tm)] == before


def test_datacheck_accept_with_nothing_proposed_keeps_the_files(root):
    files = [root.data / "overrides.csv", root.data / "ticker_map.csv"]
    before = [f.read_bytes() for f in files]
    assert _cli("datacheck").exit_code == 0
    (root.data / "data_fixes_proposed.csv").write_text(PROPOSED.splitlines()[0] + "\n", encoding="utf-8")
    r = _cli("datacheck", "--accept-proposed")
    assert r.exit_code == 0 and "0" in r.output
    assert [f.read_bytes() for f in files] == before


def test_an_emptied_file_is_a_clear_error(root):
    for name, load in (("overrides.csv", load_overrides), ("ticker_map.csv", load_ticker_map)):
        (root.data / name).write_bytes(b"\xef\xbb\xbf")
        with pytest.raises(BuildError, match="empty"):
            load(root.data / name)


# ------------------------------------------------------------------ decided series are not called suspect
def test_decided_series_are_no_longer_reported_as_suspect(root, fx_cfg, monkeypatch):
    from src.data.coverage import build_coverage

    monkeypatch.setattr("src.data.build_panel.SUSPECT_MEDIAN_DOLLAR_VOLUME", 1e15)     # every series looks thin
    ov = root.data / "overrides.csv"
    ov.write_text(ov.read_text(encoding="utf-8").rstrip("\n") + "\nS10,all,exclude,true,another company\n"
                  "S11,2020-12-31,exclude_until,true,masked for its whole membership\n", encoding="utf-8")
    (root.data / "identity_notes.csv").write_text("id,action,until,target,evidence\nS12,keep,,,checked\n",
                                                  encoding="utf-8")
    build(fx_cfg, root, "fixture", log=QUIET)
    sus = set(build_coverage(fx_cfg, root)["suspect_series"])
    assert "S13" in sus and not {"S10", "S11", "S12"} & sus
    assert not {"S10", "S11", "S12"} & set(pd.read_csv(root.data / "overrides_suggested.csv")["id"])
    q = pd.read_csv(root.data / "data_quality.csv")
    low = q[q["flag"] == "low_dollar_volume"].set_index("id")["overridden"]
    assert low[["S10", "S11", "S12"]].all() and not low["S13"]                         # still on record as flagged


# ------------------------------------------------------------------ built data that no longer matches
@pytest.mark.parametrize("name", ["overrides.csv", "ticker_map.csv"])
def test_backtest_refuses_when_a_confirmed_file_changed_after_build(root, fx_cfg, name):
    load_dev_data(fx_cfg, root)
    p = root.data / name
    raw = p.read_bytes()
    p.write_bytes(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))                 # line endings are not a change
    load_dev_data(fx_cfg, root)
    p.write_bytes(raw + (b"S11,2017-06-15,event_return,0.05,x\n" if name == "overrides.csv" else b"AAA,BBB,,x\n"))
    with pytest.raises(EngineError, match=f"{name}.*build"):
        load_dev_data(fx_cfg, root)


def test_backtest_refuses_a_panel_file_changed_after_build(root, fx_cfg):
    p = root.processed / "panel_dev.parquet"
    df = pd.read_parquet(p)
    df.loc[df.index[len(df) // 2], "adj_close"] *= 1.01
    df.to_parquet(p, index=False)
    with pytest.raises(EngineError, match="panel_dev.parquet.*build"):
        load_dev_data(fx_cfg, root)


def _edit_overrides(root):
    p = root.data / "overrides.csv"
    p.write_bytes(p.read_bytes() + b"S11,2017-06-15,event_return,0.05,x\n")


def test_a_refusal_for_missing_build_is_not_a_trial(root):
    _edit_overrides(root)
    r = _cli("backtest", "--period", "train")
    assert r.exit_code != 0 and "build" in r.output and "ledgered" not in r.output
    assert not root.ledger.exists() and not (root.runs.exists() and any(root.runs.iterdir()))
    r = _cli("research", "--yes")
    assert r.exit_code != 0 and "build" in r.output and "--resume" not in r.output
    assert not (root.runs / "research").exists()
    r = _cli("handtrace", "--date", "2017-12-29")
    assert r.exit_code == 2 and "build" in r.output


def test_a_run_is_not_current_while_a_confirmed_fix_waits_for_build(fx_pair, fx_cfg, root):
    from src.runs import is_stale, reusable_pair

    shutil.copytree(fx_pair[0].runs, root.runs)
    va = reusable_pair(root, fx_cfg)[1]
    assert not is_stale(root, va)
    _edit_overrides(root)
    assert reusable_pair(root, fx_cfg) is None and is_stale(root, va)
    before = root.ledger.read_bytes()
    r = _cli("walkforward")
    assert r.exit_code != 0 and "WARNING" in r.output and "build" in r.output
    assert root.ledger.read_bytes() == before


def test_open_baseline_builds_first_when_a_confirmed_fix_waits(root, fx_cfg, monkeypatch):
    import run_lab

    steps = []
    monkeypatch.setattr(run_lab, "_guard_real", lambda fixture: None)
    monkeypatch.setattr(run_lab, "_ctx", lambda fixture, config=None: (root, fx_cfg))
    monkeypatch.setattr(run_lab, "_step", lambda args: steps.append(args[0]))
    monkeypatch.setattr(run_lab, "_show_runs", lambda fixture: None)
    monkeypatch.setattr(run_lab, "_launch", lambda *a: None)
    args = ["open", "--mode", "baseline", "--yes", "--no-app"]
    assert CliRunner().invoke(app, args).exit_code == 0 and steps[0] == "backtest"
    steps.clear()
    _edit_overrides(root)
    assert CliRunner().invoke(app, args).exit_code == 0 and steps[:3] == ["build", "backtest", "backtest"]


# ------------------------------------------------------------------ mining results belong to the data
def test_mining_results_of_other_data_are_not_reused(root, monkeypatch):
    from src.mining.placebo import g5p_pass, placebo_path
    from src.mining.store import load_candidates, new_session, passed, save_candidates

    d = new_session(root, "eval", {"snapshot_id": "fixture"})
    save_candidates(d, [{"session_id": d.name, "idx": 0, "created_utc": "2026-01-01T00:00:00Z",
                         "snapshot_id": "fixture", "expr": "-ts_sum(ret, 21)", "hash": "ab", "status": "evaluated",
                         "g5_pass": True}])
    old = placebo_path(root, "fixture", "perm_ab.json")
    old.parent.mkdir(parents=True)
    from src.runs import data_fingerprint

    old.write_text(json.dumps({"pass": True, "data_hash": data_fingerprint(root)}), encoding="utf-8")
    assert len(passed(root, "fixture")) == 1 and g5p_pass(root, "fixture", "ab") is True
    monkeypatch.setattr("src.runs.data_fingerprint", lambda _: "f" * 64)
    assert len(load_candidates(root, "fixture")) == 0 and len(passed(root, "fixture")) == 0
    assert len(load_candidates(root)) == 1                                             # nothing is deleted
    assert g5p_pass(root, "fixture", "ab") is None
    assert placebo_path(root, "fixture", "perm_ab.json") != old and old.exists()


# ------------------------------------------------------------------ every command says what it did
def test_commands_without_a_run_folder_write_a_manifest_too(root):
    for args, name in ((("datacheck",), "datacheck"), (("tickermap", "suggest"), "tickermap_suggest"),
                       (("breakdown",), "breakdown")):
        r = _cli(*args)
        assert r.exit_code == 0, r.output
        m = json.loads((root.reports / "manifests" / f"{name}.json").read_text(encoding="utf-8"))
        assert m["command"].startswith(" ".join(args)) and m["snapshot_id"] == "fixture"


def test_unknown_method_is_refused_before_anything_is_created(root):
    r = _cli("backtest", "--period", "train", "--methods", "foo")
    assert r.exit_code != 0 and "unknown methods" in r.output and "ledgered" not in r.output
    assert not root.runs.exists() or not any(root.runs.iterdir())
