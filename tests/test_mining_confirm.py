"""E5 confirm on validation (once per frozen shortlist) and the Alphalens export."""

import json

import numpy as np
import pandas as pd
import pytest

from src.ledger import read_ledger
from src.mining.alphalens_report import export_alphalens
from src.mining.confirm import ConfirmRefused, confirm, freeze_shortlist
from src.mining.dsl import parse
from src.mining.miner import build_miner_input
from src.mining.pipeline import MiningError, evaluate_expressions, prepare
from src.mining.score import score_candidate
from src.mining.store import load_candidates
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import PLANTED, make_synthetic

QUIET = lambda *_: None  # noqa: E731


@pytest.fixture(scope="module")
def croot(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    root = tmp_path_factory.mktemp("confirm")
    make_synthetic(root, seed=fx_cfg.seed, planted="reversal")
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=QUIET)
    build_coverage(fx_cfg, paths)
    evaluate_expressions(fx_cfg, paths, [{"expr": PLANTED["reversal"]}, {"expr": "log(volume / ts_mean(volume, 21))"}], actor="human",
                         log=QUIET)
    from src.mining.placebo import g5p_for_passers

    g5p_for_passers(fx_cfg, paths, prepare(fx_cfg, paths, log=QUIET), log=QUIET)   # a shortlist needs G5 and G5p (E6.2)
    return paths


def _confirm_rows(paths):
    led = read_ledger(paths.ledger)
    return led[led["experiment_type"] == "mined_factor_confirm"]


def test_no_passer_means_nothing_to_confirm(tmp_path, fx_cfg):
    with pytest.raises(MiningError, match="G5"):
        freeze_shortlist(Paths(repo=REPO, root=tmp_path, fixture=True), fx_cfg, "fixture")


def test_planted_shortlist_confirms_once_and_stays_away_from_the_miner(croot, fx_cfg):
    sl = freeze_shortlist(croot, fx_cfg, "fixture")
    assert [i["expr"] for i in sl["items"]] == [PLANTED["reversal"]] and len(sl["hash"]) == 16
    assert freeze_shortlist(croot, fx_cfg, "fixture")["hash"] == sl["hash"]   # frozen = deterministic
    n_cand = len(load_candidates(croot, "fixture"))
    res = confirm(fx_cfg, croot, log=QUIET)
    it = res["items"][0]
    assert res["hash"] == sl["hash"] and it["confirmed"] is True, it["reasons"]
    assert it["ic_mean"] > 0 and it["q5q1_mean"] > 0
    assert len(it["ic_halves"]) == 2 and all(h > 0 for h in it["ic_halves"] + it["q5q1_halves"])
    rows = _confirm_rows(croot)
    assert len(rows) == 1 and set(rows["period"]) == {"validation"} and rows.iloc[0]["notes"].startswith("CONFIRMED")
    assert (res["dir"] / "result.json").exists() and (res["dir"] / "shortlist.json").exists()

    with pytest.raises(ConfirmRefused, match="already confirmed"):
        confirm(fx_cfg, croot, log=QUIET)
    assert len(_confirm_rows(croot)) == 1           # a refused confirm writes nothing

    assert len(load_candidates(croot, "fixture")) == n_cand
    text = json.dumps(build_miner_input(load_candidates(croot, "fixture"), fx_cfg)).lower()
    assert "validation" not in text and "confirm" not in text


def test_alphalens_ic_matches_the_lab(croot, fx_cfg, tmp_path):
    ctx = prepare(fx_cfg, croot, log=QUIET)
    node = parse(PLANTED["reversal"])
    files = export_alphalens(ctx, node, tmp_path / "al")
    assert {"alphalens_ic.csv", "alphalens_quantile_returns.csv", "alphalens_turnover.csv", "ic.png",
            "quantile_returns.png", "README.md"} <= {p.name for p in files}
    ours = score_candidate(ctx, node, seed=1)["series"].set_index("date")["ic"].dropna()
    al = pd.read_csv(tmp_path / "al" / "alphalens_ic.csv", parse_dates=["date"]).set_index("date").iloc[:, 0]
    common = ours.index.intersection(al.index)
    assert len(common) == len(ours) == len(al)
    assert np.allclose(al.loc[common].to_numpy(), ours.loc[common].to_numpy(), atol=1e-9, rtol=0)
    readme = (tmp_path / "al" / "README.md").read_text(encoding="utf-8")
    assert "transaction costs" in readme and "train" in readme


def test_cli_report_runs_and_second_confirm_is_refused(croot, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(croot.root))
    r = CliRunner().invoke(app, ["mine", "report", "--fixture"])
    assert r.exit_code == 0, r.output
    assert "alphalens" in r.output.lower()
    r2 = CliRunner().invoke(app, ["mine", "confirm", "--fixture"])
    assert r2.exit_code != 0 and "already confirmed" in r2.output


def test_old_level_passer_is_not_a_passer_anymore(tmp_path, fx_cfg):
    """A stored G5 pass of a formula that the unit rule now rejects can never reach confirm (plan Review Focus 3)."""
    from src.mining.store import new_session, passed, save_candidates

    paths = Paths(repo=REPO, root=tmp_path, fixture=True)
    d = new_session(paths, "eval", {"snapshot_id": "fixture"})
    base = {"session_id": d.name, "created_utc": "2026-01-01T00:00:00Z", "snapshot_id": "fixture", "period": "train",
            "actor": "human", "source": "human", "status": "evaluated", "g5_pass": True, "ic_t": 5.0}
    save_candidates(d, [{**base, "idx": 0, "expr": "rank(adj_close)", "hash": "aaaaaaaaaaaaaaaa"},
                        {**base, "idx": 1, "expr": "-ts_sum(ret, 21)", "hash": "bbbbbbbbbbbbbbbb"}])
    assert list(passed(paths, "fixture")["expr"]) == ["rank(adj_close)", "-ts_sum(ret, 21)"]   # raw store
    assert list(passed(paths, "fixture", fx_cfg.mining)["expr"]) == ["-ts_sum(ret, 21)"]       # current rule


def test_shortlist_ignores_a_stored_pass_the_unit_rule_now_rejects(tmp_path, fx_cfg):
    from src.mining.store import new_session, save_candidates

    paths = Paths(repo=REPO, root=tmp_path, fixture=True)
    d = new_session(paths, "eval", {"snapshot_id": "fixture"})
    save_candidates(d, [{"session_id": d.name, "idx": 0, "created_utc": "2026-01-01T00:00:00Z",
                         "snapshot_id": "fixture", "period": "train", "actor": "human", "source": "human",
                         "status": "evaluated", "g5_pass": True, "ic_t": 5.0, "expr": "rank(adj_close)",
                         "hash": "aaaaaaaaaaaaaaaa"}])
    with pytest.raises(MiningError, match="no formula has passed G5"):
        freeze_shortlist(paths, fx_cfg, "fixture")
