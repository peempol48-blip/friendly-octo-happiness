"""S&P 500 Factor Lab — read-only app (CLAUDE.md §13.2). No computation, no network, no key.

Run:  uv run streamlit run app.py
Every number on screen is read from pipeline output files (metrics.json, *.parquet, reports/).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_model import (
    NOT_INVESTABLE,
    agent_table,
    banners,
    factor_tables,
    load_context,
    method_tables,
)

st.set_page_config(page_title="S&P 500 Factor Lab", layout="wide")


@st.cache_data(show_spinner=False)
def read_parquet(path: str, mtime: float, filters=None, columns=None) -> pd.DataFrame:
    return pd.read_parquet(path, filters=filters, columns=columns)


def pq(path: Path, filters=None, columns=None) -> pd.DataFrame:
    return read_parquet(str(path), path.stat().st_mtime, filters, columns)


def show(table) -> None:
    st.markdown(f"**{table.title}**")
    st.dataframe(table.df, hide_index=True, width="stretch", alt=table.title)


# ----------------------------------------------------------------------------- source + banners
forced = os.environ.get("FACTOR_LAB_APP_SOURCE")
if forced in ("real", "fixture"):
    source = forced
else:
    source = st.sidebar.radio("Data", ["real", "fixture"], format_func=lambda s: {
        "real": "Real data (runs/)", "fixture": "Fixture: synthetic market (runs_fixture/)"}[s])
ctx = load_context(fixture=(source == "fixture"))

st.title("S&P 500 Factor Lab")
st.caption("Momentum and Low Vol on point-in-time S&P 500 members; four ways to mix them by market state.")
if ctx.fixture:
    st.info("FIXTURE: these numbers come from the synthetic test market, not from real prices.")
for b in banners(ctx):
    st.warning(b)

if ctx.validation is None or ctx.train is None:
    st.info("No valid train + validation run pair yet. Run `run_lab.py backtest --period train` and "
            "`--period validation` (real data needs the human checkpoints in human_checks.yaml).")
    if ctx.coverage:
        st.json(ctx.coverage)
    st.stop()

period = st.sidebar.radio("Period", ["validation", "train"])
m = ctx.validation if period == "validation" else ctx.train
run_dir: Path = m["_dir"]
st.sidebar.markdown(f"Run `{m['run_id']}`  \n{m['period_start']} to {m['period_end']}, {m['n_months']} months  \n"
                    f"G0: {'PASS' if m['g0']['pass'] else 'FAIL'}")

names = ["1 · เลือกเดือน", "2 · อันดับมีความหมายไหม", "3 · สภาพตลาดช่วยไหม", "4 · การทดลองของ Agent"]
if ctx.holdout_dir:
    names.append("5 · Holdout")
tabs = st.tabs(names)

# ----------------------------------------------------------------------------- 1. month
with tabs[0]:
    states = pq(run_dir / "market_state.parquet")
    dates = list(states["date"].dt.strftime("%Y-%m-%d"))
    t_str = st.selectbox("Rebalance date T (signals use data up to the close of T)", dates, index=len(dates) - 1)
    t = pd.Timestamp(t_str)
    srow = states[states["date"] == t].iloc[0]
    st.markdown(f"Market state at T: **{srow['state']}** (trend {srow['trend']}, vol21 percentile "
                f"{srow['vol_pct']:.1f})")
    scores = pq(run_dir / "scores.parquet", filters=[("date", "==", t)])
    uni_p = ctx.paths.processed / "universe.parquet"
    uni = pq(uni_p, filters=[("date", "==", t)]) if uni_p.exists() else pd.DataFrame(columns=["id"])
    members = uni.drop(columns=["date"], errors="ignore").merge(
        scores.drop(columns=["date", "priced"]), on="id", how="left")
    members["eligible"] = members["mom_eligible"].fillna(False) | members["lv_eligible"].fillna(False)
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"Members: **{len(members)}**")
    c2.markdown(f"Eligible for a factor: **{int(members['eligible'].sum())}**")
    c3.markdown(f"Missing a price: **{int((~members['priced'].astype(bool)).sum())}**")
    st.dataframe(members, hide_index=True, width="stretch",
                 alt="Index members at T with price status, signal values, ranks and sleeves")
    elig_ids = members.loc[members["eligible"], "id"].tolist()
    if elig_ids:
        sym = st.selectbox("Trace a stock", elig_ids)
        r = members.set_index("id").loc[sym]
        pdev = ctx.paths.processed / "panel_dev.parquet"
        if pdev.exists():
            px_ = pq(pdev, filters=[("id", "==", sym)], columns=["date", "adj_close", "adj_open", "close"])
            px_ = px_[px_["date"] <= t].sort_values("date").tail(253).reset_index(drop=True)
            st.markdown(f"Cutoff: **{t_str}** (close of T). Trades at the open of T+1.")
            if len(px_) == 253:
                st.markdown(f"P[T-21] = {px_['adj_close'].iloc[-22]:.4f} on {px_['date'].iloc[-22].date()}; "
                            f"P[T-252] = {px_['adj_close'].iloc[0]:.4f} on {px_['date'].iloc[0].date()}")
            st.dataframe(pd.DataFrame([{
                "MOM (raw)": r["mom"], "valid returns (252d)": r["mom_n"], "MOM pct rank": r["mom_pct"],
                "MOM quintile": r["mom_q"], "in MOM sleeve": bool(r["in_mom_sleeve"]),
                "LV (raw)": r["lv"], "valid returns (63d)": r["lv_n"], "LV pct rank": r["lv_pct"],
                "LV quintile": r["lv_q"], "in LV sleeve": bool(r["in_lv_sleeve"])}]), hide_index=True,
                alt=f"Signal trace for {sym} at {t_str}")
            st.plotly_chart(px.line(px_, x="date", y="adj_close", title=f"{sym}: adjusted close used (253 days to T)"),
                            width="stretch", alt=f"Adjusted close of {sym} over the 253 trading days that end at T")

# ----------------------------------------------------------------------------- 2. ranking
with tabs[1]:
    for tb in factor_tables(m):
        show(tb)
    ic = pq(run_dir / "ic_series.parquet")
    st.plotly_chart(px.bar(ic, x="date", y="ic", color="factor", barmode="group", title="Monthly Rank IC"),
                    width="stretch", alt="Monthly rank IC of Momentum and Low Vol over the period")
    fs = pq(run_dir / "factor_strength.parquet")
    st.markdown("**Relative downside (ActiveDD21) — explanation only, never used for weights**")
    st.dataframe(fs.tail(12), hide_index=True, width="stretch",
                 alt="Relative strength and relative downside of the two sleeves, last twelve rebalances")
    lit = ctx.paths.repo / "docs" / "literature_mapping.md"
    if lit.exists():
        with st.expander("Literature mapping (Shu & Mulvey 2024)"):
            st.markdown(lit.read_text(encoding="utf-8"))
    else:
        st.caption("Literature mapping not supplied (docs/literature_mapping.md comes from the Master Spec).")

# ----------------------------------------------------------------------------- 3. methods
with tabs[2]:
    st.caption(f"static_matched_*: {NOT_INVESTABLE}.")
    for tb in method_tables(m):
        show(tb)
    nav = pq(run_dir / "portfolio_nav.parquet", filters=[("cost_bps", "==", 7.0), ("haircut", "==", "base")])
    st.plotly_chart(px.line(nav, x="date", y="nav", color="method", title="NAV after 7 bps costs (same months)"),
                    width="stretch", alt="Net asset value of every method after costs over the same months")
    gp = ctx.validation["_dir"] / "gates.json"
    if gp.exists():
        from src.gates import explain

        st.markdown("**Gates (decided by code from metrics.json)**")
        for line in explain(json.loads(gp.read_text(encoding="utf-8"))):
            st.text(line)
    else:
        st.caption("Gates not evaluated yet: run `run_lab.py gates --latest`.")

# ----------------------------------------------------------------------------- 4. agent
with tabs[3]:
    if ctx.agent_dir is None:
        st.info("No agent experiment yet: run `run_lab.py agent`.")
    else:
        d = ctx.agent_dir
        prop = json.loads((d / "proposal.json").read_text(encoding="utf-8"))
        if prop.get("mock"):
            st.error("MOCK AGENT — the proposal came from config demo_default, not from an LLM"
                     + (f" ({prop['mock_reason']})." if prop.get("mock_reason") else "."))
        else:
            st.info(f"Proposed by {prop.get('source')}; reviewed by {prop.get('reviewer')}.")
        variant = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        exp = prop["experiment"]
        st.markdown(f"**Parent run:** `{prop['parent_run_id']}`  \n**Variant run:** `{variant['run_id']}`  \n"
                    f"**The one changed rule:** `{exp['type']}` {exp['params']}")
        st.markdown(f"**Question:** {prop['question']}")
        st.markdown(f"**Hypothesis:** {prop['hypothesis']}")
        show(agent_table(variant, ctx.validation))
        review = json.loads((d / "review.json").read_text(encoding="utf-8"))
        g4 = json.loads((d / "g4.json").read_text(encoding="utf-8"))
        st.markdown(f"**Reviewer:** veto = {review['veto']} ({review.get('reason')})  \n"
                    f"**G4:** {'PASS' if g4['pass'] else 'FAIL'}"
                    + ("" if g4["pass"] else " — not met: " + "; ".join(g4["reasons"])))
        st.markdown("---")
        st.markdown((d / "memo.md").read_text(encoding="utf-8"))

# ----------------------------------------------------------------------------- 5. holdout
if ctx.holdout_dir:
    with tabs[4]:
        st.markdown((ctx.holdout_dir / "summary.md").read_text(encoding="utf-8"))
