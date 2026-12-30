"""Local data boundary. Never guess missing event times or feed rights."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .fixture import generate

SCHEMA = {
    "securities": "security_id ticker ticker_valid_from ticker_valid_to exchange available_at",
    "membership": "security_id effective_from effective_to available_at",
    "sectors": "security_id sector valid_from valid_to available_at",
    "bars": "security_id bar_start bar_end available_at open high low close volume adjustment_basis",
    "corporate_actions": "security_id type effective_at available_at split_ratio dividend",
    "news_versions": "news_id version_id published_at available_at ingested_at timestamp_precision headline body_or_excerpt source_url content_hash",
    "events": "event_id event_cluster_id event_family primary_security_id event_time available_at scheduled_flag entities scope evidence_ids extraction_version precision_flag direction severity",
    "edges": "src_id dst_id edge_type weight valid_from valid_to available_at evidence_id",
    "flow_observations": "security_or_fund_id observed_at available_at measure_type value units scope",
    "context": "timestamp available_at feature_name value vintage",
    "fundamentals": "security_id metric period_end filed_at available_at value units",
}
REQUIRED = tuple(SCHEMA)[:8] + ("sources_manifest",)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_table(path, rename=None):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(
            path,
            dtype={
                k: "string"
                for k in [
                    "security_id",
                    "src_id",
                    "dst_id",
                    "news_id",
                    "event_id",
                    "evidence_ids",
                    "event_cluster_id",
                    "primary_security_id",
                    "version_id",
                ]
            },
        )
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError("CSV or Parquet required")
    return df.rename(columns=rename or {})


def asof(df, t, start=None, end=None):
    ok = df.available_at.le(t)
    if start:
        ok &= df[start].le(t) & (df[end].isna() | df[end].gt(t))
    return df.loc[ok]


def normalize(k, d):
    missing = set(SCHEMA[k].split() + ["source"]) - set(d)
    if missing:
        raise ValueError(f"{k} requires {sorted(missing)}")
    d = d.copy()
    for col in d:
        if col.endswith(("_at", "_from", "_to")) or col in (
            "event_time",
            "bar_start",
            "bar_end",
            "timestamp",
        ):
            if (
                not isinstance(d[col].dtype, pd.DatetimeTZDtype)
                and not d[col].dropna().astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all()
            ):
                raise ValueError(f"{k}.{col} missing timezone")
            d[col] = pd.to_datetime(d[col], utc=True, format="mixed")
            if not col.endswith("_to") and d[col].isna().any():
                raise ValueError(f"{k}.{col} unknown time")
        elif col.endswith("_id") or col in ("evidence_ids", "ticker"):
            d[col] = d[col].astype("string")
    if d.source.isna().any():
        raise ValueError(f"{k} missing source")
    if k == "news_versions":
        d = d.drop_duplicates()
        if d.duplicated(["news_id", "version_id"]).any():
            raise ValueError("Conflicting news version")
    if k == "events":
        for field in ("surprise", "revenue_exposure"):
            if field not in d:
                d[field] = np.nan
    return d


def audit(tables, c, clock, report):
    b = tables["bars"]
    e = tables["events"]
    a = tables["corporate_actions"]
    news = tables["news_versions"]
    ids = set(tables["securities"].security_id)
    strict = c.mode == "research"
    errors = report["blockers"]

    def check(ok, reason):
        if not ok:
            errors.append(reason)

    for k, d in tables.items():
        if k not in ("edges", "corporate_actions", "flow_observations"):
            check(len(d) > 0, k + " is empty")
        if strict:
            check(not d.source.astype(str).str.contains("SYNTHETIC", case=False).any(), k + " simulated")
        for key in ("security_id", "primary_security_id", "src_id", "dst_id"):
            if key in d:
                check(set(d[key].dropna()) <= ids, f"{k}: unknown {key}")
    check("SPY" in ids and "SPY" in set(b.security_id), "missing SPY")
    check(not b.duplicated(["security_id", "bar_start"]).any(), "duplicate bar")
    check((b.adjustment_basis == "raw").all(), "raw prices required")
    check(
        np.isfinite(b[["open", "high", "low", "close", "volume"]]).all().all()
        and (
            (b.volume >= 0)
            & (b.low > 0)
            & (b.high >= b[["open", "close"]].max(axis=1))
            & (b.low <= b[["open", "close"]].min(axis=1))
        ).all(),
        "invalid OHLCV",
    )
    pos = clock.opens.get_indexer(b.bar_start)
    check((pos >= 0).all() and (clock.closes[pos] == b.bar_end).all(), "invalid session")
    check(
        (b.available_at >= b.bar_end).all() and (b.available_at <= clock.checks[pos]).all(),
        "daily feed must arrive between close and checkpoint",
    )
    check(
        a.type.isin(["split", "dividend"]).all()
        and a.effective_at.isin(clock.opens).all()
        and (a.available_at <= a.effective_at).all(),
        "unknown terminal action or unverified action time",
    )
    check(
        a.loc[a.type == "split", "split_ratio"].gt(0).all()
        and a.loc[a.type == "dividend", "dividend"].ge(0).all(),
        "invalid actions",
    )
    check(not a.duplicated(["effective_at", "security_id", "type"]).any(), "duplicate actions")
    check(
        e.event_id.is_unique and e.event_cluster_id.notna().all() and e.event_family.notna().all(),
        "event identifiers",
    )
    check(
        e.direction.isin([-1, 0, 1]).all() and e.severity.between(0, 1).all(),
        "direction or severity invalid",
    )
    check(
        (e.available_at >= e.event_time).all() and (news.available_at >= news.published_at).all(),
        "pre-publication event/news",
    )
    check(e.precision_flag.isin(["date", "exact"]).all(), "unreliable event precision")
    if strict:
        from .clock import end_of_date

        for df, flag, field in [
            (e, "precision_flag", "event_time"),
            (news, "timestamp_precision", "published_at"),
        ]:
            check(df[flag].isin(["date", "exact"]).all(), "unknown timestamp precision")
            for row in df[df[flag] == "date"].to_dict("records"):
                check(
                    row[field] >= end_of_date(row["source_date"], row["source_timezone"]),
                    "premature date-only record",
                )
    evidence = news.groupby("news_id").available_at.min()
    for x in e.itertuples():
        if any(
            i not in evidence or evidence[i] > x.available_at for i in str(x.evidence_ids).split("|")
        ):
            errors.append("unavailable evidence " + str(x.event_id))
    for k, s, t in [
        ("membership", "effective_from", "effective_to"),
        ("sectors", "valid_from", "valid_to"),
        ("securities", "ticker_valid_from", "ticker_valid_to"),
    ]:
        d = tables[k].sort_values(["security_id", s])
        check(
            (d[t].isna() | d[s].lt(d[t])).all()
            and not (d[t].isna() | d[t].gt(d.groupby("security_id")[s].shift(-1)))
            .where(d.groupby("security_id")[s].shift(-1).notna(), False)
            .any(),
            k + " interval overlap",
        )
    graph = tables["edges"]
    check(
        (graph.valid_to.isna() | graph.valid_to.gt(graph.valid_from)).all()
        and graph.weight.between(0, 1).all()
        and graph.evidence_id.notna().all(),
        "invalid edge",
    )
    if "flow_observations" in tables:
        flows = tables["flow_observations"]
        check(
            flows.measure_type.isin(["observed_fund_flow", "order_flow_pressure"]).all()
            and (flows.available_at >= flows.observed_at).all(),
            "flow provenance",
        )
    start = clock.bounds(c.splits.train)[0] - 121
    stop = clock.bounds(c.splits.holdout)[1]
    actual = b.assign(day=pos).groupby("security_id").day.agg(set).to_dict()
    gaps = {}
    for row in tables["membership"].itertuples():
        left = max(start, clock.checks.searchsorted(row.effective_from))
        right = min(
            stop, clock.checks.searchsorted(row.effective_to) if pd.notna(row.effective_to) else stop
        )
        absent = sorted(set(range(left, right)) - actual.get(row.security_id, set()))
        if absent:
            gaps.setdefault(str(row.security_id), []).extend(str(clock.days[i].date()) for i in absent)
    if strict:
        check(tables["sectors"].sector.nunique() >= 11, "incomplete sector coverage for full index")
        for pair in (c.splits.train, c.splits.calibration, c.splits.holdout):
            left, right = clock.bounds(pair)
            points = clock.checks.searchsorted(e.available_at)
            check(((points >= left) & (points < right - 10)).any(), f"No mature events in {pair}")
        check(not gaps, "membership price gaps or missing terminal prices")
        check(set(range(start, stop)) <= actual.get("SPY", set()), "benchmark coverage")
        check("SPY" not in set(tables["membership"].security_id), "SPY cannot be a stock candidate")
        # Check dated master coverage in chunks without filling forward unknown sectors.
        for i in range(start, stop):
            t = clock.checks[i]
            m = asof(tables["membership"], t, "effective_from", "effective_to")
            members = set(m.security_id)
            secs = asof(tables["sectors"], t, "valid_from", "valid_to")
            syms = asof(tables["securities"], t, "ticker_valid_from", "ticker_valid_to")
            if len(members) != len(
                tables["membership"].loc[
                    (tables["membership"].effective_from <= t)
                    & (
                        tables["membership"].effective_to.isna()
                        | (tables["membership"].effective_to > t)
                    )
                ]
            ):
                errors.append(f"unavailable constituent at {t.date()}")
                break
            if (
                not members
                or not members <= set(secs.dropna(subset=["sector"]).security_id)
                or not members <= set(syms.security_id)
                or syms.ticker.duplicated().any()
            ):
                errors.append(f"dated master or sector coverage {t.date()}")
                break
    report["full_universe"] = strict and not errors and not gaps
    report.update(
        price_gaps=gaps,
        rows={k: len(v) for k, v in tables.items()},
        event_clusters=int(e.event_cluster_id.nunique()),
        by_year_family=e.groupby([e.available_at.dt.year, "event_family"])
        .event_cluster_id.nunique()
        .rename("clusters")
        .reset_index()
        .to_dict("records"),
    )
    if graph.empty:
        report["warnings"].append("No graph evidence: graph-free only")


def ingest(c, clock):
    report = {"mode": c.mode, "blockers": [], "warnings": [], "hashes": {}, "required_columns": SCHEMA}
    tables = {}
    try:
        if c.mode == "fixture":
            raw = generate(c, clock)
            report["hashes"] = {
                k: hashlib.sha256(
                    pd.util.hash_pandas_object(d, index=False).values.tobytes()
                ).hexdigest()
                for k, d in raw.items()
            }
        else:
            for k in REQUIRED:
                path = c.inputs.get(k)
                if not path or not path.is_file():
                    report["blockers"].append(f"Supply {k}: {path or 'unset'}")
            for k in sorted(set(SCHEMA) - set(REQUIRED)):
                if not c.inputs.get(k):
                    report["warnings"].append("optional input unavailable: " + k)
            if report["blockers"]:
                return {}, report
            rights = yaml.safe_load(c.inputs["sources_manifest"].read_text(encoding="utf8"))
            if any(
                rights.get(i) is not True
                for i in [
                    "historical_constituents_verified",
                    "delistings_verified",
                    "availability_verified",
                    "actions_verified",
                    "coverage_verified",
                ]
            ):
                report["blockers"].append("Incomplete source attestations")
            raw = {}
            for k, p in c.inputs.items():
                if not p:
                    continue
                if k not in REQUIRED and not p.is_file():
                    report["warnings"].append("optional input unavailable: " + k)
                    continue
                report["hashes"][k] = digest(p)
                if k == "sources_manifest":
                    continue
                meta = rights.get("tables", {}).get(k, {})
                if (
                    meta.get("authorized") is not True
                    or meta.get("sha256") != report["hashes"][k]
                    or not meta.get("license")
                ):
                    report["blockers"].append("Verify rights and sha256: " + k)
                else:
                    raw[k] = read_table(p, meta.get("rename"))
            if report["blockers"]:
                return {}, report
        tables = {k: normalize(k, v) for k, v in raw.items()}
        audit(tables, c, clock, report)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, yaml.YAMLError, IndexError) as exc:
        report["blockers"].append(f"{type(exc).__name__}: {exc}")
    return tables, report
