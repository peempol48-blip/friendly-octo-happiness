"""E5 scoring, gate G5, ledger trials, duplicates and the prereg addendum guard."""

import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from src.checkpoints import CheckpointError, require_prereg_section
from src.gates import g5_gate
from src.ledger import read_ledger, trials_matching
from src.mining.pipeline import evaluate_expressions
from src.mining.store import load_candidates
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import PLANTED, make_synthetic


@pytest.fixture(scope="module")
def planted(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    root = tmp_path_factory.mktemp("planted")
    make_synthetic(root, seed=fx_cfg.seed, planted="reversal")
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=lambda *_: None)
    build_coverage(fx_cfg, paths)
    return paths


def _items(exprs):
    return [{"expr": e, "hypothesis": "test", "rationale": "test", "source": "human"} for e in exprs]


def test_planted_signal_passes_g5(planted, fx_cfg):
    out = evaluate_expressions(fx_cfg, planted, _items([PLANTED["reversal"]]), actor="human", log=lambda *_: None)
    row = out.iloc[0]
    assert row["status"] == "evaluated" and bool(row["causality"]) is True
    assert row["ic_mean"] > 0 and row["ic_t"] >= 3.0 and row["q5q1_mean"] > 0 and row["q5q1_t"] >= 3.0
    assert row["coverage"] >= 0.8 and abs(row["corr_mom"]) <= 0.7
    assert bool(row["g5_pass"]) is True, row["g5_reasons"]


def test_noise_formulas_rarely_pass(fx_built, fx_cfg):
    # unitless versions of the earlier level formulas (unit rule, QUESTIONS.md R25): all ten must be scored
    noise = ["ts_std(volume, 10) / ts_mean(volume, 63)", "ts_rank(adj_close, 60)",
             "delta(volume, 5) / ts_mean(volume, 63)", "ts_rank(adj_high, 20)", "-ts_corr(ret, volume, 63)",
             "ts_mean(volume, 21) / ts_mean(volume, 126)", "adj_high / adj_low", "ts_max(ret, 10)",
             "-ts_min(ret, 10)", "log(volume / ts_mean(volume, 21))"]
    out = evaluate_expressions(fx_cfg, fx_built, _items(noise), actor="human", log=lambda *_: None)
    assert len(out) == 10 and list(out["status"]) == ["evaluated"] * 10
    assert int(out["g5_pass"].fillna(False).astype(bool).sum()) <= 1


def test_constant_formula_is_rejected_for_coverage(fx_built, fx_cfg):
    out = evaluate_expressions(fx_cfg, fx_built, _items(["ts_std(ret * 0, 5)"]), actor="human",
                               log=lambda *_: None)
    row = out.iloc[0]
    assert not bool(row["g5_pass"]) and "coverage" in row["g5_reasons"]
    assert pd.isna(row["active_sharpe_m"])  # never invested: no Sharpe enters the DSR variance


def test_duplicates_and_parse_errors_are_rejected_but_ledgered(fx_built, fx_cfg):
    before = trials_matching(fx_built.ledger, "train", "mined_factor")[0]
    out = evaluate_expressions(fx_cfg, fx_built,
                               _items(["ts_mean(ret,5)+rank(ret)", "rank(ret) + ts_mean(ret, 5)", "nope(ret)"]),
                               actor="human", log=lambda *_: None)
    assert list(out["status"]) == ["evaluated", "rejected", "rejected"]
    assert "duplicate" in out.iloc[1]["reason"] and "unknown operator" in out.iloc[2]["reason"]
    after = trials_matching(fx_built.ledger, "train", "mined_factor")[0]
    assert after - before == 3
    led = read_ledger(fx_built.ledger)
    mined = led[led["experiment_type"] == "mined_factor"]
    assert len(mined) == len(load_candidates(fx_built))


def test_g5_gate_rules(fx_cfg):
    good = {"ic": {"mean": 0.05, "nw_t": 3.2}, "q5_q1": {"mean": 0.01, "nw_t": 3.1}, "coverage": 0.95,
            "causality": True, "corr": {"mom": 0.2, "lv": -0.1}}
    assert g5_gate(fx_cfg, good, dsr=0.97)["pass"]
    for change, why in ((("ic", "nw_t", 2.9), "IC"), (("q5_q1", "mean", -0.01), "Q5"), ((None, "coverage", 0.5), "coverage"),
                        ((None, "causality", False), "causality"), (("corr", "mom", 0.75), "corr")):
        bad = {k: (dict(v) if isinstance(v, dict) else v) for k, v in good.items()}
        sect, key, val = change
        if sect:
            bad[sect][key] = val
        else:
            bad[key] = val
        g = g5_gate(fx_cfg, bad, dsr=0.97)
        assert not g["pass"] and any(why in r for r in g["reasons"]), (change, g["reasons"])
    assert not g5_gate(fx_cfg, good, dsr=0.90)["pass"]


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)


def test_prereg_section_must_be_in_the_tagged_prereg(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "prereg.md").write_text("# prereg\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "a")
    _git(tmp_path, "tag", "prereg-v1")
    with pytest.raises(CheckpointError):
        require_prereg_section(tmp_path, "Addendum E5")
    (tmp_path / "prereg.md").write_text("# prereg\n## Addendum E5\n", encoding="utf-8")
    _git(tmp_path, "commit", "-qam", "b")
    with pytest.raises(CheckpointError):  # still missing at the tag
        require_prereg_section(tmp_path, "Addendum E5")
    _git(tmp_path, "tag", "-f", "prereg-v1")
    require_prereg_section(tmp_path, "Addendum E5")


def test_cli_real_mining_refused_without_tagged_addendum(clean_repo, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_REAL_ROOT", str(tmp_path / "real"))  # a broken guard cannot reach real data

    (clean_repo / "human_checks.yaml").write_text(
        "prereg_approved: true\nticker_map_confirmed: true\ncoverage_accepted: true\n", encoding="utf-8")
    (clean_repo / "prereg.md").write_text("# prereg\n", encoding="utf-8")
    _git(clean_repo, "add", ".")
    _git(clean_repo, "commit", "-q", "-m", "checks")
    _git(clean_repo, "tag", "prereg-v1")
    r = CliRunner().invoke(app, ["mine", "eval", "--expr", "-ts_sum(ret, 21)"])
    assert r.exit_code != 0 and "Addendum E5" in r.output


def test_cli_mine_eval_fixture(planted, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(planted.root))
    r = CliRunner().invoke(app, ["mine", "eval", "--expr", "-ts_mean(ret, 21)", "--fixture"])
    assert r.exit_code == 0, r.output
    assert "G5" in r.output
    assert SimpleNamespace is not None and isinstance(load_candidates(planted), pd.DataFrame)


def test_score_reports_false_when_restatement_fails(fx_built, fx_cfg, monkeypatch):
    """The G5 "causality" check is causality_ok AND restatement_ok (prereg Addendum E5, extended check)."""
    from src.mining.dsl import parse
    from src.mining.pipeline import prepare
    from src.mining.score import score_candidate

    ctx = prepare(fx_cfg, fx_built, log=lambda *_: None)
    node = parse("-ts_sum(ret, 21)")
    assert score_candidate(ctx, node, seed=1)["causality"] is True
    monkeypatch.setattr("src.mining.score.restatement_ok", lambda *a, **k: False, raising=False)
    assert score_candidate(ctx, node, seed=1)["causality"] is False
