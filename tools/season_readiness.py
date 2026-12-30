"""Read-only development diagnostics. Run from the repo with python -m tools.season_readiness."""

import argparse
import json

import numpy as np
import pandas as pd

from src.config import config_hash, load_config
from src.engine import decision_dates, load_dev_data
from src.manifest import sha256_file
from src.paths import get_paths
from src.states import episode_ids, market_state_at


def verify_build(paths, cfg):
    root = paths.processed
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("config_hash") != config_hash(cfg) or manifest.get("snapshot_id") != cfg.data.snapshot_id:
        raise ValueError("Build and current config/snapshot differ. Check the build before interpreting coverage.")
    for name in ("build_manifest.json", "universe.parquet", "calendar.parquet",
                 "panel_dev.parquet", "price_status.parquet"):
        if sha256_file(root / name) != manifest["outputs"].get(name):
            raise ValueError(f"Unverified build file: {name}")
    build = json.loads((root / "build_manifest.json").read_text(encoding="utf-8"))
    if build["snapshot_id"] != cfg.data.snapshot_id or pd.Timestamp(build["dev_end"]) != cfg.dev_end:
        raise ValueError("Wrong development boundary or snapshot")
    return manifest["outputs"]["build_manifest.json"]


def schedule(md, cfg, period):
    if period not in ("train", "validation") or md.allow_holdout:
        raise ValueError("Development only")
    first, last = cfg.period_bounds(period)
    if last >= cfg.holdout_start:
        raise ValueError("Period overlaps holdout")
    dates, end = decision_dates(md, cfg, period)
    decisions = pd.DatetimeIndex(dates)
    holding = pd.DatetimeIndex([*dates[1:], end])
    # No previous decision is available at the very beginning of the universe.
    eligible = max(first.to_period("M"), md.month_ends[0].to_period("M") + 1)
    expected = pd.period_range(eligible, last.to_period("M"), freq="M")
    if (not holding.to_period("M").equals(expected)
            or not (decisions.to_period("M") + 1).equals(expected) or end >= cfg.holdout_start):
        raise ValueError(f"Missing or repeated holding month in {period}")
    return zip(decisions, holding, strict=True)


def observations(md, cfg):
    if md.allow_holdout or md.month_ends.max() >= cfg.holdout_start:
        raise ValueError("Development only")
    if cfg.period_bounds("train")[1] >= cfg.period_bounds("validation")[0]:
        raise ValueError("Overlapping periods")
    u = md.universe
    if u[["date", "id", "priced"]].isna().any().any() or u.duplicated(["date", "id"]).any():
        raise ValueError("Incomplete or duplicate membership")
    by_date = {t: g.set_index("id")["priced"] for t, g in u.groupby("date")}
    rows = []
    for period in ("train", "validation"):
        for t, end in schedule(md, cfg, period):
            view = md.panel.view(t)
            state = market_state_at(view, cfg)
            if state["trend"] not in ("up", "down"):
                raise ValueError(f"Undefined market trend at {t.date()}")
            members = by_date[t]
            px = view.tail("adj_close", 1, ids=members.index)
            if px.empty or px.index[-1] != t or not np.array_equal(np.isfinite(px.iloc[0]), members):
                raise ValueError(f"Membership and panel prices disagree at {t.date()}")
            rows.append(dict(period=period, decision=t, holding=end, month=end.month, quarter=end.quarter,
                             year=end.year, coverage=float(members.mean()), trend=state["trend"],
                             stress=state["stress"], down=state["trend"] == "down"))
    return pd.DataFrame(rows)


def summarize(frame, cfg):
    """Only necessary conditions. G3a can lose observations when MOM spreads are missing."""
    result = {}
    for period in ("train", "validation"):
        g = frame[frame.period == period].sort_values("holding").reset_index(drop=True)
        if g.empty or g.coverage.isna().any() or not g.coverage.between(0, 1).all():
            raise ValueError("Invalid coverage or empty period")
        episodes = episode_ids(g.trend)
        counts = {}
        for trend in ("up", "down"):
            mask = g.trend.eq(trend)
            n, k = int(mask.sum()), int(episodes[mask].nunique())
            counts[trend] = dict(months=n, episodes=k,
                                 short_months=max(0, cfg.gates.state_min_months - n),
                                 short_episodes=max(0, cfg.gates.state_min_episodes - k))
        stats = dict(first=str(g.holding.iloc[0].date()), last=str(g.holding.iloc[-1].date()),
                     months=len(g), mean_priced_share=float(g.coverage.mean()), trends=counts,
                     g3a_sample_blocked=any(c["short_months"] or c["short_episodes"] for c in counts.values()))
        if period == "train":
            stats["g5_coverage_blocked"] = stats["mean_priced_share"] < cfg.mining.min_coverage
        for key in ("quarter", "month", "year"):
            stats[key] = [
                dict(bucket=int(i), months=len(b), down=int(b.down.sum()), stress=int(b.stress.sum()),
                     both_trends_observed=bool(b.trend.nunique() == 2),
                     down_share=float(b.down.mean()), mean_priced_share=float(b.coverage.mean()))
                for i, b in g.groupby(key)
            ]
        result[period] = stats
    return result


def check_pair(paths, cfg, frame):
    """Cross-check a current baseline pair. Never launch a run or recompute gates."""
    from src.runs import data_fingerprint, load_metrics, reusable_pair

    pair = reusable_pair(paths, cfg)
    fingerprint = data_fingerprint(paths)
    if not pair or not fingerprint:
        raise ValueError("No verified current baseline pair")
    checked = {}
    required = {"metrics.json", "market_state.parquet", "ic_series.parquet", "quintile_returns.parquet",
                "monthly_returns.parquet", "scores.parquet"}
    for period, run in zip(("train", "validation"), pair, strict=True):
        root = run["dir"]
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
        if not required.issubset(manifest["outputs"]):
            raise ValueError(f"Incomplete {period} manifest")
        for name, digest in manifest["outputs"].items():
            if (root / name).resolve().parent != root.resolve() or sha256_file(root / name) != digest:
                raise ValueError(f"Unverified output: {name}")
        metrics = load_metrics(root)
        for key, expected in dict(run_id=root.name, config_hash=config_hash(cfg),
                                  snapshot_id=cfg.data.snapshot_id).items():
            if metrics[key] != expected or manifest[key] != expected:
                raise ValueError(f"Mismatched {key} in {period}")
        if metrics["fixture"] != paths.fixture or manifest.get("data_hash") != fingerprint:
            raise ValueError(f"Wrong data in {period}")
        g = frame[frame.period == period].set_index("decision")
        states = pd.read_parquet(root / "market_state.parquet").set_index("date").sort_index()
        monthly = pd.read_parquet(root / "monthly_returns.parquet")
        ends = pd.DatetimeIndex(sorted(monthly.date.unique()))
        if (not g.index.equals(states.index) or not ends.equals(pd.DatetimeIndex(g.holding))
                or not g.trend.equals(states.trend) or not g.stress.equals(states.stress)
                or metrics["n_months"] != len(g)):
            raise ValueError(f"Wrong holding months or states in {period}")
        scores = pd.read_parquet(root / "scores.parquet", columns=["date", "priced"])
        if not scores.groupby("date").priced.mean().reindex(g.index).equals(g.coverage):
            raise ValueError(f"Incorrect coverage in {period}")
        ic = pd.read_parquet(root / "ic_series.parquet").pivot(index="date", columns="factor", values="ic")
        q = pd.read_parquet(root / "quintile_returns.parquet").pivot(index="date", columns="factor", values="q5_q1")
        if not ic.index.equals(g.index) or not q.index.equals(g.index):
            raise ValueError(f"Missing factor month in {period}")
        halves = getattr(cfg.evaluation.subperiods, period)
        sizes = []
        for (lo, hi), row in zip(halves, metrics["diagnostics"]["subperiods"], strict=True):
            mask = g.holding.between(pd.Timestamp(lo), pd.Timestamp(hi))
            sizes.append(int(mask.sum()))
            for factor in ("mom", "lv"):
                for name, values in (("ic", ic), ("q5_q1", q)):
                    saved = row[f"{factor}_{name}_mean"]
                    mean = values.loc[mask, factor].mean()
                    if not (pd.isna(saved) and pd.isna(mean)) and (
                            saved is None or not np.isclose(mean, saved, rtol=0, atol=1e-12)):
                        raise ValueError(f"Wrong {factor} {name} mean in {period} {lo}")
        checked[period] = dict(run_id=root.name, outputs=len(manifest["outputs"]), subperiod_months=sizes)
    return checked


def report(paths, *, check_runs=False):
    cfg = load_config(paths.config)
    build_hash = verify_build(paths, cfg)
    frame = observations(load_dev_data(cfg, paths), cfg)
    runs = check_pair(paths, cfg, frame) if check_runs else None
    if verify_build(paths, cfg) != build_hash:
        raise ValueError("Build changed during analysis")
    return dict(snapshot=cfg.data.snapshot_id, fixture=paths.fixture, build_sha256=build_hash, checked_runs=runs,
                config_hash=config_hash(cfg), min_coverage=cfg.mining.min_coverage,
                min_months=cfg.gates.state_min_months, min_episodes=cfg.gates.state_min_episodes,
                periods=summarize(frame, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--check-pair", action="store_true", help="Verify existing baseline outputs too")
    parser.add_argument("--json", action="store_true", help="Include monthly and yearly detail")
    args = parser.parse_args()
    r = report(get_paths(args.fixture), check_runs=args.check_pair)
    if args.json:
        print(json.dumps(r, indent=2, allow_nan=False))
        return
    print(f"Development only | {r['snapshot']} | build {r['build_sha256'][:12]} | fixture={r['fixture']}")
    print("Necessary conditions only. No signal performance or gate pass is inferred.")
    print(f"G3a needs >= {r['min_months']} months and >= {r['min_episodes']} episodes per trend per split.")
    for period, s in r["periods"].items():
        print(f"\n{period}: {s['first']} .. {s['last']} | {s['months']} holding months")
        if r["checked_runs"]:
            run = r["checked_runs"][period]
            print(f"Checked {run['run_id']}: {run['outputs']} files, halves {run['subperiod_months']}")
        print(f"Mean priced share at decision time (coverage upper bound): {s['mean_priced_share']:.2%}")
        if period == "train":
            print(f"G5 coverage minimum {r['min_coverage']:.2%} | blocked: {s['g5_coverage_blocked']}")
        print(f"G3a sample blocked: {s['g3a_sample_blocked']}")
        for name, c in s["trends"].items():
            print(f"  {name}: {c['months']} months / {c['episodes']} episodes")
        for b in s["quarter"]:
            note = "" if b["both_trends_observed"] else " | insufficient data to compare trends"
            print(f"  Q{b['bucket']} down {b['down']}/{b['months']} ({b['down_share']:.1%}), "
                  f"stress {b['stress']}/{b['months']}{note}")


if __name__ == "__main__":
    main()
