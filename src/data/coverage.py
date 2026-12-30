"""Coverage report (CLAUDE.md §9.3 rule 7). Limited to dates before the holdout start.

priced_share       = members with a price at T / members
computable_share_f = members eligible for factor f / members
"""

from __future__ import annotations

import html

import pandas as pd

from src.manifest import write_json
from src.pit import Panel
from src.signals import compute_signals

BANNER = "ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น"


def coverage_table(cfg, paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = Panel.load(paths.processed, holdout_start=cfg.holdout_start)
    uni = pd.read_parquet(paths.processed / "universe.parquet")
    uni = uni[uni["date"] <= cfg.dev_end]
    recs = []
    for t, grp in uni.groupby("date"):
        ids = grp["id"].tolist()
        sig = compute_signals(panel.view(t), ids, cfg)
        n = len(ids)
        recs.append({"date": t, "members": n, "priced": int(grp["priced"].sum()),
                     "priced_share": grp["priced"].sum() / n,
                     "computable_share_mom": sig["mom_eligible"].sum() / n,
                     "computable_share_lv": sig["lv_eligible"].sum() / n})
    cov = pd.DataFrame(recs)
    miss = uni[~uni["priced"]].groupby(["id", "missing_reason"]).size().rename("missing_months")
    miss = miss.reset_index().sort_values(["missing_months", "id"], ascending=[False, True])
    return cov, miss


def build_coverage(cfg, paths) -> dict:
    cov, miss = coverage_table(cfg, paths)
    paths.reports.mkdir(parents=True, exist_ok=True)
    with (paths.reports / "coverage_report.csv").open("w", encoding="utf-8", newline="") as fh:
        cov.assign(date=cov["date"].dt.date).to_csv(fh, index=False, lineterminator="\n", float_format="%.6f")
    yearly = cov.groupby(cov["date"].dt.year)["priced_share"].min()
    banner = bool((yearly < cfg.data.coverage_warn).any())
    summary = {
        "coverage_warn": cfg.data.coverage_warn,
        "banner": banner,
        "banner_text": BANNER if banner else "",
        "yearly_min_priced_share": {str(k): float(v) for k, v in yearly.items()},
        "months": int(len(cov)),
        "last_date": str(cov["date"].max().date()) if len(cov) else None,
        "mean_priced_share": float(cov["priced_share"].mean()) if len(cov) else None,
        "mean_computable_share_mom": float(cov["computable_share_mom"].mean()) if len(cov) else None,
        "mean_computable_share_lv": float(cov["computable_share_lv"].mean()) if len(cov) else None,
    }
    suspect = pd.DataFrame(columns=["id", "member_from", "member_to", "median_dollar_volume", "decided"])
    qp = paths.data / "data_quality.csv"
    if qp.exists():
        q = pd.read_csv(qp)
        suspect = q.loc[q["flag"] == "low_dollar_volume", ["id", "date", "end_date", "value", "overridden"]]
        suspect = suspect.rename(columns={"date": "member_from", "end_date": "member_to",
                                          "value": "median_dollar_volume", "overridden": "decided"})
    summary["suspect_series"] = sorted(suspect.loc[~suspect["decided"].astype(bool), "id"])      # still undecided
    write_json(paths.reports / "coverage_summary.json", summary)
    (paths.reports / "coverage_report.html").write_text(_html(cfg, cov, miss, yearly, summary, suspect),
                                                        encoding="utf-8", newline="\n")
    return summary


def _html(cfg, cov, miss, yearly, summary, suspect) -> str:
    def table(df, fmt):
        head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(fmt(c, v))}</td>" for c, v in r.items()) + "</tr>"
                       for _, r in df.iterrows())
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    def f(c, v):
        if isinstance(v, float):
            return f"{v:.3f}"
        if isinstance(v, pd.Timestamp):
            return v.strftime("%Y-%m-%d")
        return str(v)

    yr = pd.DataFrame({"year": yearly.index.astype(str), "min_priced_share": yearly.values})
    ban = (f'<p class="banner">{BANNER} (yearly minimum priced share below {cfg.data.coverage_warn:.2f})</p>'
           if summary["banner"] else "")
    css = ("body{font-family:system-ui,sans-serif;margin:2rem;max-width:70rem}table{border-collapse:collapse;"
           "font-size:.85rem;margin:1rem 0}td,th{border:1px solid #ccc;padding:.2rem .5rem;text-align:right}"
           ".banner{background:#fff3cd;border:1px solid #e0b000;padding:.6rem}")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>Coverage report</title><style>{css}</style>"
            f"</head><body><h1>Coverage report</h1>{ban}"
            f"<p>Dates covered: {f('d', cov['date'].min())} to {summary['last_date']} (development data only; "
            f"the holdout is not read).</p>"
            f"<h2>Yearly minimum priced share</h2>{table(yr, f)}"
            f"<h2>Suspect series ({len(suspect)})</h2><p>Members whose Yahoo series trades less than the "
            f"data-hygiene threshold while in the index: probably a different security under the same ticker. "
            f"Rows with decided = True are settled: excluded or masked in <code>data/overrides.csv</code>, or checked "
            f"and kept in <code>data/identity_notes.csv</code>. The others stay in the data until the human decides "
            f"(<code>data/overrides_suggested.csv</code>).</p>{table(suspect, f)}"
            f"<h2>Top missing names</h2>{table(miss.head(40), f)}"
            f"<h2>Monthly coverage</h2>{table(cov, f)}</body></html>")
