"""Ex-post impact study. No object from this module is a predictor."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control


def fit_market(returns, j, day, minimum):
    r = returns[day - 120 : day - 20][:, [-1, j]]
    r = r[np.isfinite(r).all(axis=1)]
    if len(r) < minimum or np.ptp(r[:, 0]) < 1e-12:
        return np.nan, np.nan
    return np.linalg.lstsq(np.c_[np.ones(len(r)), r[:, 0]], r[:, 1], rcond=None)[0]


def effect(pair, alpha, beta):
    if not len(pair) or not np.isfinite(pair).all():
        return np.nan, np.nan
    ar = pair[:, 1] - alpha - beta * pair[:, 0]
    return ar.sum(), np.prod(1 + pair[:, 1]) - 1


def blocks(intervals):
    """Closed session ranges. Treat a common boundary open as a shared observation."""
    lab = np.empty(len(intervals), int)
    last = -1
    k = -1
    for i, (a, b) in sorted(enumerate(intervals), key=lambda x: x[1][0]):
        if a > last:
            k += 1
        last = max(last, b)
        lab[i] = k
    return lab


def regime(x):
    return 1 if x > 0.02 else -1 if x < -0.02 else 0


def study(events, m, c):
    days = [x.day for x in events]
    valid = np.arange(121, len(m.ret) - 20)
    clean = valid[np.all(np.abs(valid[:, None] - np.array(days)) > 40, axis=1)]
    # Fixed seed, prior dates only. No post-event matching variables.
    rng = np.random.default_rng(c.seed)
    out = []
    for ev in events:
        day = ev.day
        pool = clean[clean < day - 40]
        pool = [
            p
            for p in pool
            if regime(m.mom20[p - 1, -1]) == regime(m.mom20[day - 1, -1])
            and abs(m.vol[p - 1, -1] - m.vol[day - 1, -1]) < 0.003
        ]
        ctrl = int(rng.choice(pool)) if pool else None
        for j, sector in m.universe(day).items():
            alpha, beta = fit_market(m.ret, j, day, c.event.min_estimation_pairs)
            ac, bc = (
                fit_market(m.ret, j, ctrl, c.event.min_estimation_pairs) if ctrl else (np.nan, np.nan)
            )
            for a, b in c.event.descriptive_windows:
                car, raw = effect(m.ret[day + a : day + b + 1][:, [-1, j]], alpha, beta)
                placebo = (
                    effect(m.ret[ctrl + a : ctrl + b + 1][:, [-1, j]], ac, bc)[0]
                    if ctrl and j in m.universe(ctrl)
                    else np.nan
                )
                out.append(
                    {
                        "cluster": ev.event_cluster_id,
                        "security_id": m.ids[j],
                        "sector": sector,
                        "family": ev.event_family,
                        "event_time": ev.event_time,
                        "available_at": ev.available_at,
                        "day": day,
                        "left": a,
                        "right": b,
                        "alpha": alpha,
                        "beta": beta,
                        "ar": m.ret[day, j] - alpha - beta * m.ret[day, -1],
                        "car": car,
                        "raw": raw,
                        "gap": m.gap[day, j],
                        "control_day": ctrl,
                        "placebo_car": placebo,
                        "quality": "ok" if np.isfinite(car) else "incomplete",
                        "overlapping": sum(day + a <= x <= day + b for x in days) > int(a <= 0 <= b),
                    }
                )
    frame = pd.DataFrame(out)
    summary = []
    for (fam, a, b), g in frame.groupby(["family", "left", "right"]):
        avg = g.groupby("day").car.mean().dropna()
        labels = blocks([(x + a, x + b) for x in avg.index])
        vals = avg.groupby(labels).mean().values
        lo = hi = p = np.nan
        if len(vals) >= c.validation.min_independent_groups:
            sims = rng.choice(vals, (c.models.bootstrap_reps, len(vals))).mean(axis=1)
            lo, hi = np.quantile(sims, [0.025, 0.975])
            p = (1 + (np.abs(sims - vals.mean()) >= abs(vals.mean())).sum()) / (len(sims) + 1)
        summary.append(
            {
                "family": fam,
                "left": a,
                "right": b,
                "independent_blocks": len(vals),
                "mean_block_car": np.mean(vals) if len(vals) else np.nan,
                "lower": lo,
                "upper": hi,
                "p": p,
            }
        )
    stats = pd.DataFrame(summary)
    ok = stats.p.notna()
    stats["fdr"] = np.nan
    if ok.any():
        stats.loc[ok, "fdr"] = false_discovery_control(stats.loc[ok, "p"].values)
    return frame, stats
