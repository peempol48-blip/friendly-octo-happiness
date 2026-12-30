import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Event Rotation | Research", layout="wide")
st.title("Event Rotation")
mode = st.sidebar.radio("ชุดข้อมูล • Mode", ["fixture", "research"])
root = Path("artifacts") / mode
if not (root / "LATEST").exists():
    st.warning("ยังไม่มีผลการวิจัยในโหมดนี้")
    if (root / "data_audit.json").exists():
        st.json(json.loads((root / "data_audit.json").read_text(encoding="utf8")))
    st.stop()
folder = root / (root / "LATEST").read_text(encoding="utf8").strip()


def read(name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))


def table(name):
    return pd.read_parquet(folder / (name + ".parquet"))


manifest = read("manifest")
if manifest["mode"] != mode:
    st.error("Mode mismatch")
    st.stop()
if mode == "fixture":
    st.warning("ข้อมูลจำลอง • SIMULATED ONLY  |  ใช้ตรวจการทำงานของระบบ ห้ามตีความเป็นผลลงทุนจริง")
else:
    st.info("Historical paper simulation • ไม่มีการส่งคำสั่งซื้อขาย")
st.caption(f"{manifest['run_id']}  /  {manifest['alpha_status']}  /  XNYS · UTC  /  SPY")
cfg = read("config")
val = read("validation")
pred = table("decisions")
h = st.sidebar.selectbox("ระยะถือ • Sessions", [1, 3, 5])
sub = pred[pred.horizon == h]
cols = st.columns(4)
for col, key in zip(cols, ["Candidate", "Wait", "Abstain"]):
    col.metric(key, f"{(sub.status == key).sum():,}")
cols[3].metric("Event clusters", sub.cluster.nunique())
st.caption("นับเป็นหุ้น × เหตุการณ์ × รอบประเมิน  •  หนึ่งเหตุการณ์อาจมีหลายรอบ")
one, two, three, four = st.tabs(["Event explorer", "Rotation", "Portfolio", "Validation"])
with one:
    candidates = sub.sort_values(
        ["status", "checkpoint"],
        key=lambda v: v.map({"Candidate": 0, "Wait": 1, "Abstain": 2}) if v.name == "status" else v,
    )
    cluster = st.selectbox("เหตุการณ์ • Cluster", candidates.cluster.unique())
    group = sub[sub.cluster == cluster].sort_values(["rank", "security_id"])
    offset = st.radio(
        "รอบประเมินหลังข่าว • Sessions", sorted(group.offset.unique().tolist()), horizontal=True
    )
    g = group[group.offset == offset]
    stock = st.selectbox("หลักทรัพย์ • Security", g.security_id.tolist())
    row = g[g.security_id == stock].iloc[0]
    realized = table("outcomes")
    result = realized[(realized.key == row.key) & (realized.horizon == h)].iloc[0]
    ev = table("events")
    current = ev[ev.event_id == row.event_id].iloc[0]
    st.markdown(f"#### {row.family}  ·  {stock}  ·  {row.status}")
    st.write(
        f"Source {current.primary_security_id}   /   Decision {row.decision_at}   /   Entry {result.entry_at}   /   Exit {result.exit_at}"
    )
    st.caption("ผลที่เกิดขึ้นภายหลัง • ตัวเลขด้านล่างไม่ถูกใช้สร้างสัญญาณ")

    def pct(x):
        return "—" if pd.isna(x) else f"{x:+.2%}"

    for col, k, label in zip(
        st.columns(4),
        ["total_impact", "missed_reaction", "remaining", "opportunity_decay"],
        ["ทั้งหมด", "ก่อนเข้าซื้อ", "หลังเข้าซื้อ", "ผลต่างเมื่อเข้าช้า"],
    ):
        col.metric(label, pct(result[k]))
    st.caption(
        "ผลต่างเมื่อเข้าช้าเทียบกับการเข้าที่ราคาเปิดแรกหลังรับข่าวและประมวลผล โดยใช้เวลาออกเดียวกัน ค่าว่างหมายถึงข้อมูลไม่พอ"
    )
    st.dataframe(
        g[
            [
                "security_id",
                "sector",
                "status",
                "reason",
                "evidence_count",
                "p_net_excess",
                "expected_net",
                "lower_net",
                "interval_low",
                "interval_high",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    kb = table("knowledge")
    st.write(
        "หลักฐานที่มี ณ เวลาตัดสินใจ",
        {"news": row.evidence_ids, "edges": row.edge_ids or "Unknown", "novelty": row.ood_status},
    )
    st.dataframe(kb[(kb.key == row.key) & (kb.horizon == h)], hide_index=True)
with two:
    impacts = table("event_impacts")
    imp = impacts[impacts.cluster == cluster].copy()
    imp["window"] = imp.left.astype(str) + " … " + imp.right.astype(str)
    heat = (
        imp.groupby(["sector", "window"], sort=False)
        .car.median()
        .unstack()
        .reindex(columns=imp.window.unique())
    )
    st.subheader("Median cumulative abnormal return")
    st.plotly_chart(
        px.imshow(
            heat,
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            text_auto=".2%",
            aspect="auto",
        ),
        width="stretch",
    )
    evidence = table("rotation_evidence")
    e = evidence[evidence.key.isin(g.key)]
    st.caption("Relative rotation จากราคาและปริมาณซื้อขายเป็นหลักฐานทางอ้อม")
    for label in ["observed_fund_flow", "order_flow_pressure"]:
        st.write(label, "Unavailable" if e[label].isna().all() else "See dated evidence below")
    st.dataframe(e, hide_index=True)
    edges = table("graph_edges")
    st.write("Dated relationships")
    st.dataframe(
        edges[
            (edges.src_id == current.primary_security_id)
            & (edges.valid_from <= row.decision_at)
            & (edges.valid_to.isna() | (edges.valid_to > row.decision_at))
            & (edges.available_at <= row.decision_at)
        ],
        hide_index=True,
    )
with three:
    st.subheader("Paper portfolio • 1 session")
    pf = table("portfolio")
    cost = st.select_slider(
        "ค่าซื้อขายต่อด้าน • bps",
        options=sorted(pf.bps.unique().tolist()),
        value=cfg["policy"]["one_way_cost_bps"],
    )
    choices = pf[pf.bps == cost].model.unique().tolist()
    models = st.multiselect("Strategies", choices, default=["M2", "M6", "MatchedSPY"])
    plot = pf[(pf.bps == cost) & pf.model.isin(models)]
    st.plotly_chart(px.line(plot, x="date", y="nav", color="model"), width="stretch")
    t = table("trades")
    st.dataframe(t[(t.model.isin(models)) & (t.bps == cost)], hide_index=True)
with four:
    st.subheader("M6 vs M2 • paired net returns")
    st.json(val["primary"])
    st.json(val["forecasts"][str(h)], expanded=False)
    st.json(read("data_audit"), expanded=False)
    st.download_button("Download report", (folder / "report.md").read_bytes(), "report.md")
