"""Regularized baselines, causal splits, calibration and selective forecasting."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .knowledge import cases
from .study import blocks

LADDER = [
    ["mom20"],
    ["pre5", "pre20", "vol", "market", "market_vol", "drawdown", "regime"],
    ["offset", "direction", "severity", "surprise", "revenue", "own", "signed_own", "regime_event"],
    [
        "competitor",
        "supplier",
        "customer",
        "substitution",
        "initial_substitution",
        "contagion",
        "supply_effect",
        "client_effect",
    ],
    ["history", "peer_history", "similarity", "evidence_count"],
    ["relative", "rvol", "breadth", "sector_strength"],
]


def design(train, test, level):
    fields = [field for layer in LADDER[:level] for field in layer]
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    a, b = imp.fit_transform(train[fields]), imp.transform(test[fields])
    if level >= 3:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        cat = ["family", "scope"]
        a = np.c_[a, enc.fit_transform(train[cat])]
        b = np.c_[b, enc.transform(test[cat])]
    scale = StandardScaler()
    return scale.fit_transform(a), scale.transform(b)


def fold(df, clock, c, pair):
    a, b = clock.bounds(pair)
    # Use whole clusters. Exclude labels touching the embargo or next partition.
    first = df.groupby("cluster").checkpoint.transform("min")
    last = df[["exit", "available_session"]].max(axis=1).groupby(df.cluster).transform("max")
    return df[
        (first >= a)
        & (last < b - c.splits.embargo_sessions)
        & df.available_session.notna()
        & df.valid_input
    ].copy()


def group_labels(df):
    once = df.groupby("cluster").agg(a=("entry", "min"), b=("exit", "max"))
    codes = blocks(list(zip(once.a, once.b)))
    return df.cluster.map(dict(zip(once.index, codes))).to_numpy(dtype=int)


def tune(train, clock, c):
    start, end = c.splits.train
    results = []
    known = train[["exit", "available_session"]].max(axis=1)
    eligible = (
        train.assign(known=known).groupby("cluster").agg(a=("checkpoint", "min"), b=("known", "max"))
    )
    for date in pd.date_range(pd.Timestamp(start) + pd.DateOffset(years=1), end, freq="QS"):
        bound = clock.bounds((date, date + pd.DateOffset(months=3)))[0]
        until = clock.bounds((date, date + pd.DateOffset(months=3)))[1] - 1

        fit = train[train.cluster.isin(eligible.index[eligible.b < bound - c.splits.embargo_sessions])]
        test = train[train.cluster.isin(eligible.index[(eligible.a >= bound) & (eligible.b < until)])]
        if test.empty or fit.empty or fit.net.gt(0).nunique() < 2:
            continue
        x, z = design(fit, test, 6)
        record = {
            "quarter": str(date.date()),
            "train_clusters": fit.cluster.nunique(),
            "test_clusters": test.cluster.nunique(),
            "last_exit": int(fit.exit.max()),
            "first_test": int(test.checkpoint.min()),
            "purged": int(len(train[train.checkpoint < bound]) - len(fit)),
        }
        for v in c.models.logistic_c:
            prob = LogisticRegression(C=v, max_iter=400).fit(x, fit.net > 0).predict_proba(z)[:, 1]
            record["C" + str(v)] = np.mean((prob - (test.net > 0).to_numpy()) ** 2)
        for v in c.models.ridge_alpha:
            pred = Ridge(alpha=v).fit(x, fit.excess).predict(z)
            record["A" + str(v)] = np.mean((pred - test.excess) ** 2)
        results.append(record)

    def best(prefix, values):
        return (
            min(values, key=lambda v: np.mean([r[prefix + str(v)] for r in results]))
            if results
            else values[0]
        )

    return best("C", c.models.logistic_c), best("A", c.models.ridge_alpha), results


def mean_bounds(x, y, z, groups, alpha, c):
    # Group sufficient statistics allow actual bootstrap refits without row resampling.
    x = np.c_[np.ones(len(x)), x]
    z = np.c_[np.ones(len(z)), z]
    unique = np.unique(groups)
    if len(unique) < 30:
        return np.full(len(z), np.nan)
    gx, gy = [], []
    for k in unique:
        a = x[groups == k]
        gx.append(a.T @ a)
        gy.append(a.T @ y[groups == k])
    reps = c.models.bootstrap_reps
    w = np.random.default_rng(c.seed).multinomial(
        len(unique), np.ones(len(unique)) / len(unique), size=reps
    )
    p = x.shape[1]
    penalty = np.diag([0.0] + [alpha] * (p - 1))
    mat = (w @ np.array(gx).reshape(len(unique), -1)).reshape(-1, p, p) + penalty
    coef = np.linalg.solve(mat, (w @ np.array(gy))[:, :, None])[:, :, 0]
    return np.concatenate(
        [
            np.quantile(chunk @ coef.T, 0.025, axis=1)
            for chunk in np.array_split(z, max(1, len(z) // 512))
        ]
    )


def assess(p, net, lower, supported, c):
    if not supported or not np.isfinite(p + net):
        return "Abstain", "unsupported"
    if not np.isfinite(lower):
        return "Wait", "missing_uncertainty"
    if p < c.policy.min_p_net_excess:
        return "Wait", "probability"
    if net <= 0:
        return "Wait", "net_mean"
    if lower <= 0:
        return "Wait", "lower_bound"
    return "Candidate", "eligible"


def calibration(x, y, a, b, z, groups, C, minimum):
    if len(np.unique(groups)) < minimum or len(np.unique(b)) < 2 or len(np.unique(y)) < 2:
        return np.full(len(z), np.nan)
    model = LogisticRegression(C=C, max_iter=400).fit(x, y)
    platt = LogisticRegression(C=1e3, max_iter=400).fit(model.decision_function(a)[:, None], b)
    return platt.predict_proba(model.decision_function(z)[:, None])[:, 1]


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p)
    ok = np.isfinite(p)
    if not ok.any():
        return {"n": 0}
    p, y = p[ok], y[ok]
    bins = []
    for i in range(10):
        mask = np.minimum((p * 10).astype(int), 9) == i
        if mask.any():
            bins.append([int(mask.sum()), float(p[mask].mean()), float(y[mask].mean())])
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "brier": np.mean((p - y) ** 2),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "roc_auc": roc_auc_score(y, p) if both else None,
        "pr_auc": average_precision_score(y, p) if both else None,
        "reliability": bins,
    }


def predict(x, y, m, c, *, diagnostics=True, variants=None, stress_log=None):
    reports = {}
    predictions = []
    memory = []
    clock = m.clock
    for h in c.event.horizons_sessions:
        kb = cases(x, y, c, clock, h)
        memory.append(kb)
        df = x.merge(kb, on="key", validate="1:1").merge(
            y[y.horizon == h][
                ["key", "total_return", "excess", "net", "entry", "exit", "available_session"]
            ],
            on="key",
            validate="1:1",
        )
        tr = fold(df, clock, c, c.splits.train)
        cal = fold(df, clock, c, c.splits.calibration)
        a, b = clock.bounds(c.splits.holdout)
        te = (
            df[(df.groupby("cluster").checkpoint.transform("min") >= a) & (df.checkpoint < b)]
            .copy()
            .reset_index(drop=True)
        )
        if te.empty:
            raise ValueError("No evaluation events")
        C, alpha, dev = tune(tr, clock, c)
        out = te.drop(columns=["total_return", "excess", "net", "available_session", "headline"]).copy()
        gt = group_labels(tr) if len(tr) else []
        gc = group_labels(cal) if len(cal) else []
        info = {
            "train": len(tr),
            "train_clusters": tr.cluster.nunique(),
            "calibration_clusters": cal.cluster.nunique(),
            "calibration": len(cal),
            "test": len(te),
            "train_groups": len(set(gt)),
            "calibration_groups": len(set(gc)),
            "development": dev,
            "C": C,
            "alpha": alpha,
        }
        if tr.empty or cal.empty or not dev:
            out["status"] = "Abstain"
            out["reason"] = "no_valid_development"
            for k in [
                "p_positive",
                "p_net_excess",
                "expected_return",
                "expected_net",
                "lower_net",
                "interval_low",
                "interval_high",
                *[f"M{i}" for i in range(2, 7)],
            ]:
                out[k] = np.nan
            out["ood_status"] = "insufficient"
            if diagnostics:
                info["unseen_family_stress"] = novel_stress(x, y, m, c, h, te, stress_log)
            predictions.append(out)
            reports[str(h)] = info
            continue
        # The time split is defined before reading evaluation labels.
        all_eval = pd.concat([cal, te], ignore_index=True)
        for level in range(2, 7):
            mat, design_eval = design(tr, all_eval, level)
            val, z = design_eval[: len(cal)], design_eval[len(cal) :]
            reg = Ridge(alpha=alpha).fit(mat, tr.excess)
            out[f"M{level}"] = reg.predict(z)
        out["expected_return"] = Ridge(alpha=alpha).fit(mat, tr.total_return).predict(z)
        cost = 2 * c.policy.one_way_cost_bps / 10000
        out["expected_net"] = out.M6 - cost
        out["lower_net"] = mean_bounds(mat, tr.excess.to_numpy(), z, gt, alpha, c) - cost
        enough = len(set(gc)) >= c.models.min_calibration_clusters
        residual = cal.excess.to_numpy() - reg.predict(val)
        lo, hi = np.quantile(residual, [0.025, 0.975]) if enough else (np.nan, np.nan)
        out["interval_low"] = out.expected_net + lo
        out["interval_high"] = out.expected_net + hi
        for target, field in [("total_return", "p_positive"), ("net", "p_net_excess")]:
            out[field] = calibration(
                mat, tr[target] > 0, val, cal[target] > 0, z, gc, C, c.models.min_calibration_clusters
            )
        threshold = tr.similarity.quantile(c.models.ood_similarity_quantile)
        distant = te.similarity.isna() | te.similarity.lt(threshold) | pd.isna(threshold)
        unknown = ~te.family.isin(tr.family) | te.family.isna() | te.family.eq("")
        novel = unknown | distant
        out["ood_status"] = np.where(novel, "unknown_or_distant", "in_scope")
        out["high_vol"] = te.market_vol > tr.market_vol.quantile(0.75)
        supported = (
            (~novel)
            & te.valid_input
            & (te.evidence_count >= c.models.min_comparable_clusters)
            & out.p_net_excess.notna()
            & te.family.isin(cal.family)
        )
        cols = [
            "p_positive",
            "p_net_excess",
            "expected_return",
            "expected_net",
            "lower_net",
            "interval_low",
            "interval_high",
        ]
        if variants is not None and h == c.validation.primary_horizon:
            # Diagnostic only. Remove the explicit family gates, keep the original retrieval.
            alternate = out.copy()
            ok = (
                ~distant
                & te.valid_input
                & (te.evidence_count >= c.models.min_comparable_clusters)
                & alternate.p_net_excess.notna()
            )
            alternate["status"], alternate["reason"] = zip(
                *(
                    assess(p, t, l, v, c)
                    for p, t, l, v in zip(
                        alternate.p_net_excess, alternate.expected_net, alternate.lower_net, ok
                    )
                )
            )
            alternate.loc[~ok, cols] = np.nan
            variants["gate_off"] = alternate
        out.loc[~supported, cols] = np.nan
        out["status"], out["reason"] = zip(
            *(
                assess(p, t, l, v, c)
                for p, t, l, v in zip(out.p_net_excess, out.expected_net, out.lower_net, supported)
            )
        )
        out.loc[novel, "reason"] = "ood"
        out["support_detail"] = np.select(
            [
                ~te.valid_input,
                te.family.isna() | te.family.eq(""),
                unknown,
                te.similarity.isna(),
                distant,
                te.evidence_count.lt(c.models.min_comparable_clusters),
                ~te.family.isin(cal.family),
                out.reason.eq("unsupported"),
            ],
            [
                "invalid_input",
                "missing_family",
                "unseen_family",
                "no_history",
                "distant",
                "thin_history",
                "missing_calibration_family",
                "no_probability",
            ],
            default="supported",
        )
        out.loc[~novel & (te.evidence_count < c.models.min_comparable_clusters), "reason"] = (
            "few_comparable_groups"
        )
        out.loc[~te.valid_input, "reason"] = "invalid_input"
        out["model_version"] = f"v3-h{h}-C{C}-a{alpha}"
        # Evaluation only after freeze.
        valid = te.net.notna()
        base = (tr.net > 0).mean()
        stats = tr.net.gt(0).groupby(tr.family).agg(["sum", "count"])
        variance = (stats["sum"] / stats["count"]).var()
        concentration = base * (1 - base) / variance - 1 if variance > 0 else 0
        prior_a, prior_b = (
            (concentration * base, concentration * (1 - base)) if concentration > 0 else (1.0, 1.0)
        )
        family = te.family.map((stats["sum"] + prior_a) / (stats["count"] + prior_a + prior_b)).fillna(
            base
        )
        info["family_prior"] = [prior_a, prior_b]
        info["scores"] = {
            name: metrics(te.net[mask] > 0, p[mask])
            for name, p, mask in [
                ("unconditional", pd.Series(base, index=te.index), valid & supported),
                ("family", family, valid & supported),
                ("M6", out.p_net_excess, valid & supported),
            ]
        }
        info["coverage"] = supported.mean()
        info["abstentions"] = int((out.status == "Abstain").sum())
        info["reason_counts"] = out.reason.value_counts().to_dict()
        info["threshold"] = threshold
        info["predictive_interval_coverage"] = te.net.between(out.interval_low, out.interval_high)[
            valid & supported
        ].mean()
        info["mse"] = {
            f"M{i}": np.mean((out[f"M{i}"][valid] - te.excess[valid]) ** 2) for i in range(2, 7)
        }
        ranks = te.loc[valid, ["cluster", "checkpoint", "excess"]].copy()
        ranks["score"] = out.M6[valid]
        within = ranks.groupby(["cluster", "checkpoint"])[["excess", "score"]].rank()
        info["rank_ic"] = (
            within.groupby([ranks.cluster, ranks.checkpoint]).corr().xs("score", level=-1).excess.mean()
            if len(within)
            else None
        )
        info["top_k_net_excess"] = {}
        for level in range(2, 7):
            ranked = te.loc[valid, ["checkpoint", "security_id", "net"]].copy()
            ranked["score"] = out[f"M{level}"][valid]
            best = (
                ranked.sort_values(["score", "security_id"], ascending=[False, True])
                .drop_duplicates(["checkpoint", "security_id"])
                .groupby("checkpoint")
                .head(c.policy.top_k)
            )
            info["top_k_net_excess"][f"M{level}"] = best.groupby("checkpoint").net.mean().mean()
        info["selective_risk"] = {}
        for threshold_p in (0.5, 0.6, 0.7, 0.8):
            take = valid & supported & (out.p_net_excess >= threshold_p)
            info["selective_risk"][threshold_p] = {
                "coverage": take.mean(),
                "net_loss_rate": te.loc[take, "net"].le(0).mean(),
            }
        if diagnostics:
            info["unseen_family_stress"] = novel_stress(x, y, m, c, h, te, stress_log)
        predictions.append(out)
        reports[str(h)] = info
    return pd.concat(predictions, ignore_index=True), pd.concat(memory, ignore_index=True), reports


def summarize_policy(rows):
    counts = rows.status.value_counts().to_dict()
    detail = rows.support_detail if "support_detail" in rows else rows.reason
    valid = rows.valid_input & detail.ne("no_valid_development")
    return {
        "policy": next(iter(counts)) if len(counts) == 1 else "Mixed",
        "decisions": len(rows),
        "counts": counts,
        "reasons": detail.value_counts().to_dict(),
        "abstain_rate": rows.status.eq("Abstain").mean(),
        "ood_coverage": rows.loc[valid, "ood_status"].eq("unknown_or_distant").mean()
        if valid.any()
        else None,
        "eligible_rows": int(valid.sum()),
        "coverage": rows.status.ne("Abstain").mean(),
    }


def novel_stress(x, y, m, c, h, te, stress_log=None):
    """Refit including retrieval and tuning, withholding entire event clusters before fitting."""
    result = {}
    start = m.clock.bounds(c.splits.holdout)[0]
    single = c.model_copy(update={"event": c.event.model_copy(update={"horizons_sessions": (h,)})})
    for fam, group in te.groupby("family"):
        omitted = x.loc[x.family.eq(fam), "cluster"]
        eligible = ~x.cluster.isin(omitted) & (x.checkpoint < start)
        # Only these test rows are scored. Keep whole evaluation clusters for alignment.
        subset = x[eligible | x.cluster.isin(group.cluster)].copy()
        outcomes = y[y.key.isin(subset.key) & y.horizon.eq(h)]
        out, memory, report = predict(subset, outcomes, m, single, diagnostics=False)
        rows = out[out.key.isin(group.key)].copy()
        if set(rows.key) != set(group.key):
            raise ValueError("Missing omitted-family decisions")
        if set("|".join(memory.cases).split("|")).intersection(set(omitted.astype(str))):
            raise ValueError("Omitted family in evidence bank")
        if stress_log is not None:
            stress_log.append(
                rows[
                    [
                        "key",
                        "cluster",
                        "checkpoint",
                        "security_id",
                        "family",
                        "horizon",
                        "status",
                        "reason",
                        "ood_status",
                        "valid_input",
                        "cases",
                    ]
                ].assign(support_detail=rows.get("support_detail", rows.reason))
            )
        actual = group.set_index("key").excess
        result[str(fam)] = {
            "train_clusters": report[str(h)]["train_clusters"],
            "calibration_clusters": report[str(h)]["calibration_clusters"],
            "development_folds": len(report[str(h)]["development"]),
            "heldout_clusters": group.cluster.nunique(),
            "mse": (rows.set_index("key").M6 - actual).pow(2).mean(),
            **summarize_policy(rows),
        }
    return result


def without_family(x):
    # Keep price, direction, time, scope and dated relationships. No family-derived text or interactions.
    return x.assign(family="generic", headline="", substitution=0.0, initial_substitution=0.0)
