"""Inference helpers (CLAUDE.md §11): Newey-West t, circular block bootstrap, DSR, break-even."""

from __future__ import annotations

import math

import numpy as np
import statsmodels.api as sm
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def nw_t(y, lag: int) -> float:
    """t-stat of the mean: statsmodels OLS on a constant with HAC (Bartlett) covariance."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 3 or np.allclose(y, y[0]):
        return float("nan")
    res = sm.OLS(y, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return float(res.tvalues[0])


def block_bootstrap_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """Circular block bootstrap: n_boot rows of n indices made of consecutive (mod n) blocks."""
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, n_blocks * block)[:, :n]


def _p_and_ci(stat: float, boot: np.ndarray) -> dict:
    boot = boot[np.isfinite(boot)]
    if not np.isfinite(stat) or len(boot) == 0:
        return {"p_one_sided": float("nan"), "ci90": [float("nan"), float("nan")], "n_boot": int(len(boot))}
    # H1: stat > 0. Centred bootstrap: p = P*(stat* - stat >= stat)
    p = float(np.mean(boot - stat >= stat))
    return {"p_one_sided": p, "ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
            "n_boot": int(len(boot))}


def diff_means_test(x, mask, block: int, n_boot: int, seed: int) -> dict:
    """mean(x[mask]) - mean(x[~mask]); paired circular block bootstrap over months, one-sided p."""
    x = np.asarray(x, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    ok = np.isfinite(x)
    x, mask = x[ok], mask[ok]
    a, b = x[mask], x[~mask]
    stat = float(a.mean() - b.mean()) if len(a) and len(b) else float("nan")
    out = {"diff": stat, "mean_true": float(a.mean()) if len(a) else float("nan"),
           "mean_false": float(b.mean()) if len(b) else float("nan")}
    if len(x) < 2 or not np.isfinite(stat):
        out.update({"p_one_sided": float("nan"), "ci90": [float("nan")] * 2, "n_boot": 0})
        return out
    idx = block_bootstrap_indices(len(x), block, n_boot, seed)
    xs, ms = x[idx], mask[idx]
    n_t, n_f = ms.sum(axis=1), (~ms).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (xs * ms).sum(axis=1) / n_t - (xs * ~ms).sum(axis=1) / n_f
    out.update(_p_and_ci(stat, boot))
    return out


def mean_test(x, block: int, n_boot: int, seed: int) -> dict:
    """Mean of a monthly series with a one-sided circular block bootstrap p-value (H1: mean > 0)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {"mean": float(x.mean()) if len(x) else float("nan"), "p_one_sided": float("nan"),
                "ci90": [float("nan")] * 2, "n_boot": 0, "n": int(len(x))}
    stat = float(x.mean())
    boot = x[block_bootstrap_indices(len(x), block, n_boot, seed)].mean(axis=1)
    return {"mean": stat, **_p_and_ci(stat, boot), "n": int(len(x))}


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else float("nan")


def sharpe_diff_test(a, b, block: int, n_boot: int, seed: int) -> dict:
    """Sharpe(a) - Sharpe(b) on paired monthly series; the same bootstrap indices for both."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    stat = sharpe(a) - sharpe(b)
    out = {"diff": stat, "sharpe_a": sharpe(a), "sharpe_b": sharpe(b), "n": int(len(a))}
    if len(a) < 3:
        out.update({"p_one_sided": float("nan"), "ci90": [float("nan")] * 2, "n_boot": 0})
        return out
    idx = block_bootstrap_indices(len(a), block, n_boot, seed)
    A, B = a[idx], b[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = A.mean(1) / A.std(1, ddof=1) - B.mean(1) / B.std(1, ddof=1)
    out.update(_p_and_ci(stat, boot))
    return out


def deflated_sharpe(sr: float, n_trials: int, var_sr: float, t: int, g3: float, g4: float) -> dict:
    """Bailey & Lopez de Prado (2014). sr in the series' own units (monthly); g4 = Pearson kurtosis."""
    if n_trials <= 1 or not np.isfinite(var_sr):
        sr_star = 0.0
    else:
        sr_star = float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
                                           + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))))
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    if not np.isfinite(sr) or t < 2 or not np.isfinite(denom) or denom <= 0:
        dsr = float("nan")
    else:
        dsr = float(norm.cdf((sr - sr_star) * np.sqrt(t - 1) / np.sqrt(denom)))
    return {"sr": float(sr), "sr_star": sr_star, "dsr": dsr, "n_trials": int(n_trials),
            "var_sr": float(var_sr) if np.isfinite(var_sr) else None, "t": int(t),
            "skew": float(g3), "kurtosis": float(g4)}


def dsr_for_series(x, n_trials: int, var_sr: float) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return deflated_sharpe(float("nan"), n_trials, var_sr, len(x), 0.0, 3.0)
    return deflated_sharpe(sharpe(x), n_trials, var_sr, len(x), float(skew(x)),
                           float(kurtosis(x, fisher=False)))


def break_even(f, hurdle: float, lo: float, hi: float, tol: float) -> tuple[float, bool]:
    """Smallest cost c in [lo, hi] with f(c) <= hurdle, f decreasing. Returns (c, censored_at_hi)."""
    if f(lo) <= hurdle:
        return float(lo), False
    if f(hi) > hurdle:
        return float(hi), True
    a, b = lo, hi
    while b - a > tol:
        mid = (a + b) / 2
        if f(mid) > hurdle:
            a = mid
        else:
            b = mid
    return float((a + b) / 2), False
