"""Hand-trace export (CLAUDE.md §17 M2): three stocks at one rebalance date, recomputable in a spreadsheet.

Roles: the most liquid eligible name (mean raw Close x Volume over 63 days), the median one, and one
that later terminates (if any eligible member does). Choosing the third uses later data on purpose:
it is a verification aid, not a research decision.
"""

from __future__ import annotations

import pandas as pd

from src.engine import load_dev_data
from src.manifest import utc_now, write_json
from src.signals import score_month


class HandTraceError(Exception):
    pass


INSTRUCTIONS = """# Hand trace — {date}

Recompute each number in `summary.csv` from the `<id>_prices.csv` files with a spreadsheet.
Rows are trading days; the last row is T = {date} (signals use data up to the close of T).

1. Open `<id>_prices.csv`. Column B = adj_close, column C = daily return = B(t)/B(t-1) - 1.
   With 253 rows, T is row 254 (row 1 is the header).
2. **MOM** = adj_close(T-21) / adj_close(T-252) - 1, i.e. `=B233/B2-1`
   (B233 is 21 trading days before T, B2 is 252 days before T).
   It needs at least {mom_min} valid daily returns in the 252 days ending at T: `=COUNT(C3:C254)`.
3. **LV** = -STDEV.S of the last 63 daily returns: `=-STDEV.S(C192:C254)`; needs >= {lv_min} valid.
4. **Rank**: percentile rank among the {n_mom} names eligible for MOM ({n_lv} for LV) at T, average ties
   (pandas `rank(method="average", pct=True) * 100`). Compare with `mom_pct` / `lv_pct`.
5. **Quintile**: ordinal rank r = 1..N (ties by id), q = floor((r-1)*5/N)+1. Q5 is the top and makes the
   sleeve: `in_mom_sleeve` / `in_lv_sleeve`.
6. Trades happen at the open of T+1 = {t1}.

When every number matches, set `hand_trace_verified: true` in `human_checks.yaml` (the human does this).
"""


def export_handtrace(cfg, paths, date, n: int = 3, log=print):
    md = load_dev_data(cfg, paths)
    want = pd.Timestamp(date)
    me = md.month_ends
    if want >= cfg.holdout_start:
        raise HandTraceError(f"{want.date()} is in the sealed holdout")
    cands = me[me <= want]
    if len(cands) == 0 or (want - cands[-1]).days > 31:
        raise HandTraceError(f"no universe month-end at or just before {want.date()} "
                             f"(universe {me[0].date()} .. {me[-1].date()})")
    t = cands[-1]
    view = md.panel.view(t)
    members = md.members(t)
    sc, _sk = score_month(view, members, cfg)
    sc = sc.reset_index()
    for f in ("mom", "lv"):
        sc[f"in_{f}_sleeve"] = sc[f"{f}_eligible"] & (sc[f"{f}_q"] == 5)
    elig = sc[sc["mom_eligible"] & sc["lv_eligible"]].copy()
    if elig.empty:
        raise HandTraceError(f"no eligible names at {t.date()}")
    dv = (view.tail("close", 63, ids=elig["id"]) * view.tail("volume", 63, ids=elig["id"])).mean()
    elig["liquidity"] = elig["id"].map(dv)
    elig = elig.sort_values(["liquidity", "id"], ascending=[False, True]).reset_index(drop=True)
    picks = [("highest_liquidity", elig.iloc[0]["id"]), ("median_liquidity", elig.iloc[len(elig) // 2]["id"])]
    st = md.status.set_index("id")
    term = [i for i in elig["id"] if i in st.index and st.at[i, "status"] == "terminated" and st.at[i, "last_date"] > t]
    if term:
        picks.append(("later_terminates", term[0]))
    else:
        picks.append(("lowest_liquidity_no_terminating_name", elig.iloc[-1]["id"]))
    extra = [i for i in elig["id"] if i not in {p for _, p in picks}]
    while len(picks) < n and extra:
        picks.append(("extra", extra.pop(len(extra) // 2)))
    picks = picks[:n]

    out = paths.reports / "hand_trace" / t.strftime("%Y-%m-%d")
    out.mkdir(parents=True, exist_ok=True)
    adj = view.tail("adj_close", 253)
    rows = []
    for role, i in picks:
        r = sc.set_index("id").loc[i]
        a = adj[i]
        px = pd.DataFrame({"date": a.index.strftime("%Y-%m-%d"), "adj_close": a.values,
                           "daily_return": (a / a.shift(1) - 1).values})
        with (out / f"{i}_prices.csv").open("w", encoding="utf-8", newline="") as fh:
            px.to_csv(fh, index=False, lineterminator="\n", float_format="%.10g")
        rows.append({"role": role, "id": i, "T": t.strftime("%Y-%m-%d"), "p_t": a.iloc[-1],
                     "p_t_minus_21": a.iloc[-22], "date_t_minus_21": a.index[-22].strftime("%Y-%m-%d"),
                     "p_t_minus_252": a.iloc[-253], "date_t_minus_252": a.index[-253].strftime("%Y-%m-%d"),
                     "mom": r["mom"], "mom_n": int(r["mom_n"]), "lv": r["lv"], "lv_n": int(r["lv_n"]),
                     "mom_pct": r["mom_pct"], "mom_q": r["mom_q"], "lv_pct": r["lv_pct"], "lv_q": r["lv_q"],
                     "in_mom_sleeve": bool(r["in_mom_sleeve"]), "in_lv_sleeve": bool(r["in_lv_sleeve"]),
                     "liquidity_63d": float(dv[i])})
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        pd.DataFrame(rows).to_csv(fh, index=False, lineterminator="\n", float_format="%.12g")
    t1 = md.days[md.days.searchsorted(t, side="right")] if md.days[-1] > t else "n/a"
    (out / "INSTRUCTIONS.md").write_text(INSTRUCTIONS.format(
        date=t.strftime("%Y-%m-%d"), mom_min=cfg.factors.momentum.min_obs, lv_min=cfg.factors.low_vol.min_obs,
        n_mom=int(sc["mom_eligible"].sum()), n_lv=int(sc["lv_eligible"].sum()),
        t1=t1.strftime("%Y-%m-%d") if hasattr(t1, "strftime") else t1), encoding="utf-8", newline="\n")
    write_json(out / "run_manifest.json", {"command": f"handtrace --date {date} --n {n}", "created_utc": utc_now(),
                                           "T": t.strftime("%Y-%m-%d"), "ids": [p for _, p in picks],
                                           "snapshot_id": cfg.data.snapshot_id})
    return out
