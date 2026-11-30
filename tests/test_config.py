from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, config_hash, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_experiment_config_loads_with_locked_values():
    cfg = load_config(ROOT / "config" / "experiment.yaml")
    assert cfg.version == 3
    assert cfg.seed == 20261127
    assert cfg.universe.min_eligible == 100
    assert str(cfg.periods.train[0]) == "2001-01-01"
    assert cfg.periods.holdout[1] == "snapshot_end"
    assert cfg.market_state.stress_lookback == 756
    assert cfg.weights_mom.market_only.down_stress == 0.25
    assert cfg.weights_mom.factor_only.mom_stronger == 0.65
    assert cfg.costs_bps.base == 7
    assert cfg.gates.dsr_min == 0.95


def test_fixture_config_has_same_schema_and_synthetic_dates():
    cfg = load_config(ROOT / "config" / "fixture.yaml")
    assert cfg.universe.min_eligible == 20
    assert cfg.market_state.stress_lookback == 126
    assert cfg.evaluation.bootstrap.n == 500
    assert str(cfg.periods.holdout[0]) == "2020-01-01"


def test_unknown_key_is_an_error(tmp_path):
    raw = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    raw["universe"]["surprise"] = 1
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_config_hash_is_stable_and_sensitive(tmp_path):
    p = ROOT / "config" / "experiment.yaml"
    a = load_config(p)
    b = load_config(p)
    assert config_hash(a) == config_hash(b)
    assert len(config_hash(a)) == 64
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    raw["costs_bps"]["base"] = 8
    q = tmp_path / "c.yaml"
    q.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert config_hash(load_config(q)) != config_hash(a)


def test_period_bounds_resolve_snapshot_end():
    cfg = load_config(ROOT / "config" / "experiment.yaml")
    start, end = cfg.period_bounds("holdout", data_end="2026-11-20")
    assert str(start.date()) == "2019-01-01"
    assert str(end.date()) == "2026-11-20"
    assert str(cfg.holdout_start.date()) == "2019-01-01"
    assert str(cfg.dev_end.date()) == "2018-12-31"


def test_mining_config_loads():
    cfg = load_config(ROOT / "config" / "experiment.yaml")
    m = cfg.mining
    assert (m.max_corr, m.min_coverage, m.max_len, m.max_depth, m.max_window, m.max_consts) == (0.7, 0.8, 250, 6, 252, 3)
    assert m.causality_checks == 3 and m.shortlist_max >= 1 and m.mock_expressions
    fx = load_config(ROOT / "config" / "fixture.yaml")
    assert "-ts_sum(ret, 21)" in fx.mining.mock_expressions


def test_research_config_loads():
    r = load_config(ROOT / "config" / "experiment.yaml").research
    assert (r.rounds, r.family_rest_after, r.exit_coverage_min, r.wf_min_selection_years) == (3, 2, 0.80, 5)
    assert (r.placebo_permutations, r.random_formulas) == (200, 50)
    assert r.families == ("reversal", "trend", "volatility", "liquidity", "range", "other")
    fx = load_config(ROOT / "config" / "fixture.yaml").research
    assert (fx.rounds, fx.wf_min_selection_years, fx.placebo_permutations, fx.random_formulas) == (2, 1, 50, 10)
    assert fx.families == r.families and fx.exit_coverage_min == 0.80


def test_research_unknown_key_is_an_error(tmp_path):
    raw = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    raw["research"]["surprise"] = 1
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="surprise"):
        load_config(p)


def test_mock_formulas_follow_the_unit_rule_except_the_planted_reject():
    real = load_config(ROOT / "config" / "experiment.yaml").mining.mock_expressions
    assert "rank(volume) - rank(ts_mean(volume, 63))" not in real
    assert "volume / ts_mean(volume, 63)" in real
    fx = load_config(ROOT / "config" / "fixture.yaml").mining.mock_expressions
    assert "rank(adj_close)" in fx and "ts_std(volume, 10)" not in fx and "delta(volume, 5)" not in fx
