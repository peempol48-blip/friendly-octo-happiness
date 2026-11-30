"""E6.2 placebo controls for mined formulas: permutation placebo (gate G5p) and random formulas."""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.ledger import read_ledger, trials_matching
from src.mining.confirm import freeze_shortlist
from src.mining.dsl import ast_hash, parse, unit, validate
from src.mining.pipeline import MiningError, evaluate_expressions, prepare
from src.mining.placebo import (
    g5p_for_passers,
    g5p_pass,
    ic_t,
    permutation_placebo,
    random_formulas,
    random_placebo,
)
from src.mining.score import factor_values, score_candidate
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import PLANTED, make_synthetic

QUIET = lambda *_: None  # noqa: E731


def _built(tmp_path_factory, fx_cfg, name):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    root = tmp_path_factory.mktemp(name)
    make_synthetic(root, seed=fx_cfg.seed, planted="reversal")
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=QUIET)
    build_coverage(fx_cfg, paths)
    return paths


@pytest.fixture(scope="module")
def proot(tmp_path_factory, fx_cfg):
    return _built(tmp_path_factory, fx_cfg, "placebo")


@pytest.fixture(scope="module")
def ctx(proot, fx_cfg):
    return prepare(fx_cfg, proot, log=QUIET)


def _placebo_rows(paths):
    led = read_ledger(paths.ledger)
    return led[led["experiment_type"] == "mined_placebo"]


def test_ic_t_matches_the_scoring_path(ctx):
    node = parse(PLANTED["reversal"])
    assert ic_t(ctx, factor_values(ctx, node)) == pytest.approx(score_candidate(ctx, node, seed=1)["ic"]["nw_t"],
                                                                abs=1e-9)


def test_planted_signal_beats_its_permutations(ctx, fx_cfg):
    vals = factor_values(ctx, parse(PLANTED["reversal"]))
    res = permutation_placebo(ctx, vals, n=fx_cfg.research.placebo_permutations, seed=7)
    assert res["n"] == 50 and res["pass"] is True and res["t_obs"] > res["t_p95"] > 0
    assert res["t_obs"] == pytest.approx(ic_t(ctx, vals))


def test_random_values_fail_g5p_at_about_the_nominal_rate(ctx):
    """A matched null: iid values for the same stocks and months in place of a formula. The gate is the 95th
    percentile, so about 1 in 20 passes; more than 6 of 40 would mean the placebo is miscalibrated."""
    template = factor_values(ctx, parse("-ts_sum(ret, 21)"))
    passes = 0
    for seed in range(40):
        rng = np.random.default_rng(5000 + seed)
        vals = {t: pd.Series(rng.normal(size=len(v)), index=v.index) for t, v in template.items()}
        passes += permutation_placebo(ctx, vals, n=50, seed=seed)["pass"]
    assert passes <= 6


def test_permutation_placebo_is_reproducible(ctx):
    vals = factor_values(ctx, parse("-ts_mean(ret, 5)"))
    a, b = permutation_placebo(ctx, vals, n=30, seed=3), permutation_placebo(ctx, vals, n=30, seed=3)
    assert a == b and permutation_placebo(ctx, vals, n=30, seed=4)["t_p95"] != a["t_p95"]


def test_random_formulas_are_valid_distinct_and_seeded(fx_cfg):
    a = random_formulas(fx_cfg, 10, seed=fx_cfg.seed + 701)
    assert len(a) == 10 and a == random_formulas(fx_cfg, 10, seed=fx_cfg.seed + 701)
    assert a != random_formulas(fx_cfg, 10, seed=fx_cfg.seed + 702)
    real = load_config(REPO / "config" / "experiment.yaml")
    big = random_formulas(real, real.research.random_formulas, seed=real.seed + 701)
    assert len(big) == 50 and len({ast_hash(parse(e)) for e in big}) == 50
    for e in a + big:
        validate(parse(e), real.mining)
        assert unit(parse(e)) == (0, 0)
    assert len({e.split("(")[0] for e in big}) >= 4          # not fifty copies of one template


def test_shortlist_needs_g5p(tmp_path_factory, fx_cfg):
    paths = _built(tmp_path_factory, fx_cfg, "needs_g5p")
    out = evaluate_expressions(fx_cfg, paths, [{"expr": PLANTED["reversal"]}], actor="human", log=QUIET)
    assert bool(out.iloc[0]["g5_pass"]) is True
    with pytest.raises(MiningError, match="G5p"):
        freeze_shortlist(paths, fx_cfg, "fixture")
    g5p_for_passers(fx_cfg, paths, prepare(fx_cfg, paths, log=QUIET), log=QUIET)
    assert [i["expr"] for i in freeze_shortlist(paths, fx_cfg, "fixture")["items"]] == [PLANTED["reversal"]]


def test_g5p_files_ledger_rows_and_g5_n(proot, ctx, fx_cfg):
    evaluate_expressions(fx_cfg, proot, [{"expr": PLANTED["reversal"]}, {"expr": "ts_max(ret, 10)"}], actor="human",
                         log=QUIET, ctx=ctx)
    h = ast_hash(parse(PLANTED["reversal"]))
    n_g5 = trials_matching(proot.ledger, "train", "mined_factor")[0]
    before = len(_placebo_rows(proot))
    assert g5p_pass(proot, "fixture", h) is None
    res = g5p_for_passers(fx_cfg, proot, ctx, log=QUIET)
    assert [r["hash"] for r in res] == [h] and res[0]["pass"] is True and res[0]["n"] == 50
    stored = json.loads((proot.runs / "mining_placebo" / "fixture" / f"perm_{h}.json").read_text(encoding="utf-8"))
    assert stored["t_obs"] == res[0]["t_obs"] and stored["expr"] == PLANTED["reversal"]
    rows = _placebo_rows(proot)
    assert len(rows) == before + 1 and rows.iloc[-1]["period"] == "train" and pd.isna(rows.iloc[-1]["net_sharpe_m"])
    assert g5p_pass(proot, "fixture", h) is True and g5p_pass(proot, "fixture", "0" * 16) is None
    assert g5p_for_passers(fx_cfg, proot, ctx, log=QUIET)[0]["reused"] is True
    assert len(_placebo_rows(proot)) == before + 1
    assert trials_matching(proot.ledger, "train", "mined_factor")[0] == n_g5       # placebo rows are not G5 trials


def test_random_placebo_is_stored_once_and_ledgered(proot, ctx, fx_cfg):
    n_g5 = trials_matching(proot.ledger, "train", "mined_factor")[0]
    before = len(_placebo_rows(proot))
    res = random_placebo(fx_cfg, proot, ctx, log=QUIET)
    assert res["n"] == 10 and len(res["rows"]) == 10 and res["reused"] is False
    assert res["pass_rate"] == pytest.approx(res["n_g5_pass"] / 10)
    assert {"expr", "hash", "ic_t", "q5q1_t", "g5_pass", "dsr"} <= set(res["rows"][0])
    rows = _placebo_rows(proot)
    assert len(rows) == before + 10 and rows.tail(10)["net_sharpe_m"].isna().all()
    again = random_placebo(fx_cfg, proot, ctx, log=QUIET)
    assert again["reused"] is True and again["rows"] == res["rows"] and len(_placebo_rows(proot)) == before + 10
    assert trials_matching(proot.ledger, "train", "mined_factor")[0] == n_g5


def test_cli_mine_placebo_fixture(proot, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(proot.root))
    r = CliRunner().invoke(app, ["mine", "placebo", "--fixture"])
    assert r.exit_code == 0, r.output
    assert "G5p" in r.output and "random formulas" in r.output
