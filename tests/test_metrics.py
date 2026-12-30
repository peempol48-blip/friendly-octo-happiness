"""Metric formulas against hand computation (CLAUDE.md §11, §15 'metrics')."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.eval.robust import (
    block_bootstrap_indices,
    break_even,
    deflated_sharpe,
    diff_means_test,
    nw_t,
    sharpe_diff_test,
)
from src.eval.univariate import ic_summary, spearman_ic


def test_spearman_ic_hand_example():
    s = pd.Series([1.0, 2, 3, 4, 5], index=list("abcde"))
    r = pd.Series([2.0, 1, 4, 3, 5], index=list("abcde"))
    assert spearman_ic(s, r) == pytest.approx(0.8)


def test_nw_t_matches_bartlett_formula():
    y = np.random.default_rng(5).normal(0.1, 1, 40)
    n, lag = len(y), 3
    e = y - y.mean()

    def gamma(k):
        return (e[k:] * e[: n - k]).sum() / n

    s = gamma(0) + 2 * sum((1 - k / (lag + 1)) * gamma(k) for k in range(1, lag + 1))
    assert nw_t(y, lag) == pytest.approx(y.mean() / np.sqrt(s / n))


def test_ic_summary_icir():
    ic = pd.Series([0.1, 0.0, 0.05, -0.02, 0.07])
    out = ic_summary(ic, lag=3)
    assert out["mean"] == pytest.approx(ic.mean())
    assert out["icir"] == pytest.approx(ic.mean() / ic.std(ddof=1) * np.sqrt(12))
    assert out["n"] == 5


def test_deflated_sharpe_hand_example():
    sr, n_trials, v, t, g3, g4 = 0.3, 10, 0.01, 60, -0.5, 4.0
    emc = 0.5772156649
    sr_star = np.sqrt(v) * ((1 - emc) * norm.ppf(1 - 1 / n_trials) + emc * norm.ppf(1 - 1 / (n_trials * np.e)))
    exp = norm.cdf((sr - sr_star) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    out = deflated_sharpe(sr, n_trials, v, t, g3, g4)
    assert out["sr_star"] == pytest.approx(sr_star)
    assert out["dsr"] == pytest.approx(exp)
    one = deflated_sharpe(sr, 1, float("nan"), t, g3, g4)
    assert one["sr_star"] == 0.0


def test_block_bootstrap_indices_are_circular_blocks():
    idx = block_bootstrap_indices(10, block=4, n_boot=50, seed=1)
    assert idx.shape == (50, 10)
    for row in idx:
        for k in range(0, 8, 4):
            blk = row[k:k + 4]
            assert all((blk[j + 1] - blk[j]) % 10 == 1 for j in range(len(blk) - 1))
    again = block_bootstrap_indices(10, block=4, n_boot=50, seed=1)
    assert (idx == again).all()


def test_diff_means_test_has_power_and_a_negative_control():
    rng = np.random.default_rng(0)
    up = np.tile([True] * 6 + [False] * 6, 10)
    strong = np.where(up, 0.03, -0.03) + rng.normal(0, 0.01, len(up))
    p_pos = diff_means_test(strong, up, block=6, n_boot=500, seed=3)["p_one_sided"]
    p_neg = diff_means_test(-strong, up, block=6, n_boot=500, seed=3)["p_one_sided"]
    assert p_pos < 0.05 and p_neg > 0.5


def test_sharpe_diff_test_has_power_and_a_negative_control():
    rng = np.random.default_rng(1)
    base = rng.normal(0.005, 0.04, 120)
    better = base + 0.01 + rng.normal(0, 0.002, 120)
    pos = sharpe_diff_test(better, base, block=6, n_boot=500, seed=2)
    neg = sharpe_diff_test(base, better, block=6, n_boot=500, seed=2)
    assert pos["diff"] > 0 and pos["p_one_sided"] < 0.10
    assert neg["p_one_sided"] > 0.5
    assert pos["ci90"][0] < pos["diff"] < pos["ci90"][1]


def test_break_even_bisection():
    f = lambda c: 1.0 - c / 100.0  # noqa: E731 - net Sharpe falls linearly; hurdle 0.5 at c = 50
    be, censored = break_even(f, hurdle=0.5, lo=0, hi=500, tol=0.5)
    assert abs(be - 50) <= 0.5 and not censored
    be0, _ = break_even(lambda c: 0.1, hurdle=0.5, lo=0, hi=500, tol=0.5)
    assert be0 == 0.0
    behi, cens = break_even(lambda c: 9.0, hurdle=0.5, lo=0, hi=500, tol=0.5)
    assert behi == 500 and cens


def test_subperiod_uses_the_holding_month_even_when_the_year_ends_on_a_weekend():
    from src.eval.metrics import subperiod_decisions

    ts = pd.to_datetime(["2005-11-30", "2005-12-30", "2006-01-31"])       # 31 Dec 2005 is a Saturday
    t_end = pd.Timestamp("2006-02-28")
    first = subperiod_decisions(ts, t_end, "2005-01-01", "2005-12-31")
    second = subperiod_decisions(ts, t_end, "2006-01-01", "2006-12-31")
    assert first == [ts[0]] and second == [ts[1], ts[2]]                  # the 30 Dec decision earns January 2006
