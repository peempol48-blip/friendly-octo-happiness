"""S&P 500 Factor Lab — read-only app (CLAUDE.md §13.2). No computation, no network, no key.

Run:  uv run streamlit run app.py
Every number on screen is read from pipeline output files (metrics.json, gates.json, *.parquet, reports/).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.app_model import (
    GLOSSARY,
    METHOD_DESC,
    MINING_TAB,
    NOT_INVESTABLE,
    STATE_DESC,
    agent_table,
    banners,
    column_spec,
    factor_tables,
    load_context,
    method_tables,
    mining_view,
    source_rows,
    verdicts,
)
from src.config import load_config

st.set_page_config(page_title="S&P 500 Factor Lab", layout="wide")


# ----------------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def read_parquet(path: str, mtime: float, filters=None, columns=None) -> pd.DataFrame:
    return pd.read_parquet(path, filters=filters, columns=columns)


def pq(path: Path, filters=None, columns=None) -> pd.DataFrame:
    return read_parquet(str(path), path.stat().st_mtime, filters, columns)


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def colcfg(columns) -> dict:
    """Thai label, help tooltip and number format for every column."""
    out = {}
    for c in columns:
        label, kind, help_text = column_spec(str(c))
        if kind == "bool":
            out[c] = st.column_config.CheckboxColumn(label, help=help_text)
        elif kind == "text":
            out[c] = st.column_config.TextColumn(label, help=help_text)
        else:
            fmt = {"pct": "percent", "num2": "%.2f", "num3": "%.3f", "int": "%d", "bps": "%.1f bps"}[kind]
            out[c] = st.column_config.NumberColumn(label, help=help_text, format=fmt)
    return out


def show(table) -> None:
    st.markdown(f"**{table.title}**")
    st.dataframe(table.df, hide_index=True, width="stretch", alt=table.title, column_config=colcfg(table.df.columns))


BADGE = {True: ":green-badge[ผ่าน]", False: ":red-badge[ไม่ผ่าน]", None: ":gray-badge[ยังไม่ตัดสิน]"}


def verdict_block(v: dict) -> None:
    st.markdown(f"{BADGE[v['ok']]} **{v['question']}** {v['answer']}")
    st.caption(v["evidence"])


def how_to_read(text: str) -> None:
    with st.expander("วิธีอ่านหน้านี้"):
        st.markdown(text)


# ----------------------------------------------------------------------------- source + banners
forced = os.environ.get("FACTOR_LAB_APP_SOURCE")
st.sidebar.markdown("**แหล่งข้อมูล**")
if forced in ("real", "fixture"):
    source = forced
else:
    source = st.sidebar.radio("แหล่งข้อมูล", ["real", "fixture"], label_visibility="collapsed", format_func=lambda s: {
        "real": "ข้อมูลจริง (S&P 500)", "fixture": "ข้อมูลจำลอง (ทดสอบระบบ)"}[s])
st.sidebar.caption("ข้อมูลจริง = ราคาหุ้นจริงจาก Yahoo Finance; ข้อมูลจำลอง = ตลาดสังเคราะห์ที่ใช้ตรวจว่าโปรแกรมทำงานถูก")
ctx = load_context(fixture=(source == "fixture"))
build_manifest = read_json(ctx.paths.processed / "build_manifest.json") or {}

st.title("S&P 500 Factor Lab")
st.caption("ทดสอบว่าการเลือกหุ้น S&P 500 ด้วยสัญญาณ Momentum และ Low Vol ได้ผลจริงไหม และการปรับน้ำหนักตามสภาพตลาดช่วยหรือไม่ "
           "— โค้ดเป็นผู้ตัดสินตามเกณฑ์ที่ประกาศไว้ล่วงหน้า")
if ctx.fixture:
    st.info("FIXTURE · ข้อมูลจำลอง — ตัวเลขทุกตัวในหน้านี้มาจากตลาดสังเคราะห์สำหรับทดสอบโปรแกรม ไม่ใช่ราคาจริง "
            "และไม่มีความหมายทางการลงทุน")
else:
    st.markdown(f":blue-badge[ข้อมูลจริง] snapshot `{build_manifest.get('snapshot_id', '?')}` "
                f"ราคาถึง {build_manifest.get('snapshot_data_end', '?')} (ข้อมูลตั้งแต่ปี 2019 ถูกปิดผนึกเป็น holdout)")
for b in banners(ctx):
    st.warning(b)

if ctx.validation is None or ctx.train is None:
    st.info("ยังไม่มีผล backtest ครบทั้งช่วง train และ validation: รัน `run_lab.py backtest --period train` และ "
            "`--period validation` ก่อน (ข้อมูลจริงต้องเปิด checkpoint ใน human_checks.yaml)")
    if ctx.coverage:
        st.json(ctx.coverage)
    st.stop()

st.sidebar.markdown("**ช่วงเวลาที่ดู**")
period = st.sidebar.radio("ช่วงเวลา", ["validation", "train"], label_visibility="collapsed", format_func=lambda p: {
    "validation": "validation — ช่วงยืนยันผล", "train": "train — ช่วงพัฒนา"}[p])
m = ctx.validation if period == "validation" else ctx.train
run_dir: Path = m["_dir"]
st.sidebar.caption(f"run `{m['run_id']}`  \n{m['period_start']} ถึง {m['period_end']} · {m['n_months']} เดือน · "
                   f"G0 {'ผ่าน' if m['g0']['pass'] else 'ไม่ผ่าน'}")
st.sidebar.caption("แท็บภาพรวมสรุปทั้งสองช่วง; แท็บ 1–3 แสดงช่วงที่เลือกที่นี่")

gates = read_json(ctx.validation["_dir"] / "gates.json")
variant = read_json(ctx.agent_dir / "metrics.json") if ctx.agent_dir else None
g4 = read_json(ctx.agent_dir / "g4.json") if ctx.agent_dir else None
proposal = read_json(ctx.agent_dir / "proposal.json") if ctx.agent_dir else None
cfg = load_config(ctx.paths.config)
vs = {v["key"]: v for v in verdicts(ctx.train, ctx.validation, gates, g4, cfg, variant=variant)}
mv = mining_view(ctx.paths, cfg.data.snapshot_id)

names = ["ภาพรวม", "1 · เลือกเดือน", "2 · อันดับมีความหมายไหม", "3 · สภาพตลาดช่วยไหม", "4 · การทดลองของ Agent",
         MINING_TAB]
if ctx.holdout_dir:
    names.append("5 · Holdout")
names.append("คู่มือคำศัพท์")
tabs = st.tabs(names)
tab = dict(zip(names, tabs, strict=True))

# ----------------------------------------------------------------------------- overview
with tabs[0]:
    st.subheader("ระบบนี้ทำอะไร")
    st.markdown(
        "- ทุกสิ้นเดือน ให้คะแนนหุ้นที่เป็นสมาชิก S&P 500 ณ วันนั้นด้วยสองสัญญาณ: **Momentum** "
        "(ราคาขึ้นแรงช่วง 12 เดือนก่อน) และ **Low Vol** (ราคาแกว่งน้อย)\n"
        "- ซื้อหุ้นกลุ่มคะแนนสูงสุด 20% ของแต่ละสัญญาณ แล้วผสมสองกลุ่มด้วย 4 วิธี: คงที่ 50/50 "
        "และอีก 3 วิธีที่ปรับน้ำหนักตามสภาพตลาด\n"
        "- หักต้นทุนซื้อขายทุกครั้ง แล้วให้ **โค้ดตัดสิน** ผ่านเกณฑ์ G0–G4 ที่ประกาศไว้ล่วงหน้าใน `prereg.md` "
        "ไม่มีการปรับเกณฑ์หลังเห็นผล\n"
        "- AI (Claude หรือ GPT) เสนอการทดลองเปลี่ยนกฎได้ 1 ข้อ ผลของการทดลองก็ตัดสินด้วยโค้ดเช่นกัน")

    st.subheader("คำตอบของคำถามวิจัย")
    st.caption("ไม่ผ่านเกณฑ์ไม่ได้แปลว่าโปรแกรมผิด แต่แปลว่าข้อมูลยังไม่มีหลักฐานพอ ซึ่งเป็นผลการวิจัยอย่างหนึ่ง")
    for key in ("G0", "G1_mom", "G1_lv", "G3a", "G3b", "G4"):
        verdict_block(vs[key])
    if gates is None:
        st.info("ยังไม่ได้รัน gates: รัน `run_lab.py gates --latest` เพื่อให้โค้ดตัดสินผล")

    st.subheader("ส่วนไหนใช้ข้อมูลจริง ส่วนไหนจำลอง")
    rows = source_rows(fixture=ctx.fixture, snapshot_id=build_manifest.get("snapshot_id", "?"),
                       data_end=build_manifest.get("snapshot_data_end", "?"),
                       agent_mock=bool(proposal and proposal.get("mock", True)),
                       agent_source=(proposal or {}).get("source", "ยังไม่มีการทดลอง"),
                       holdout_open=ctx.holdout_dir is not None,
                       mining_mock=(bool(mv.mock_sessions) if mv.candidates is not None else None))
    st.table(pd.DataFrame(rows).rename(columns={"part": "ส่วนของระบบ", "data": "ข้อมูลที่ใช้", "note": "หมายเหตุ"}),
             alt="ตารางบอกว่าแต่ละส่วนของระบบใช้ข้อมูลจริงหรือข้อมูลจำลอง")

    st.subheader("ข้อควรระวังก่อนอ่านผล")
    cov = ctx.coverage
    lines = []
    if cov:
        yr = cov.get("yearly_min_priced_share", {})
        if yr:
            first, last = min(yr), max(yr)
            lines.append(f"ข้อมูลราคาครอบคลุมสมาชิกดัชนีเพียง {yr[first] * 100:.0f}% (ปี {first}) ถึง {yr[last] * 100:.0f}% "
                         f"(ปี {last}) ในเดือนที่แย่ที่สุดของปี เพราะข้อมูลฟรีไม่มีหุ้นที่ถูกถอดออกไปแล้ว "
                         "ผลจึงใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น")
        sus = cov.get("suspect_series") or []
        if sus:
            lines.append(f"มีหุ้น {len(sus)} ตัวที่ข้อมูลน่าจะเป็นหลักทรัพย์อื่นที่ใช้ชื่อย่อซ้ำ ({', '.join(sus)}) "
                         "ยังอยู่ในข้อมูลจนกว่าจะสั่งตัดใน `data/overrides.csv`")
    lines += ["วิธี static_matched_* เป็นตัวเทียบที่ใช้ค่าเฉลี่ยทั้งช่วง (ต้องรู้อนาคต) จึงลงทุนจริงไม่ได้",
              "ตลาดขาลงมีน้อยครั้ง โดยเฉพาะช่วง validation ผลแยกตามสภาพตลาดจึงมักข้อมูลไม่พอ",
              "AI ที่เสนอการทดลองอาจรู้ประวัติตลาดอยู่แล้ว แม้จะไม่เห็นชื่อหุ้นหรือวันที่"]
    st.markdown("\n".join(f"- {x}" for x in lines))

    with st.expander("ขั้นตอนการทำงานของระบบ"):
        st.markdown(
            "1. `fetch` ดึงราคาหุ้น ดัชนี ดอกเบี้ย และรายชื่อสมาชิกดัชนีมาเก็บเป็น snapshot\n"
            "2. `build` จัดข้อมูล ตรวจคุณภาพ และปิดผนึกข้อมูลตั้งแต่ปี 2019 (holdout)\n"
            "3. มนุษย์ยืนยันสมมติฐานล่วงหน้า (`prereg.md`) และยอมรับคุณภาพข้อมูลใน `human_checks.yaml`\n"
            "4. `backtest` จำลองการลงทุนรายเดือนในช่วง train และ validation พร้อมบันทึกทุกการรันใน ledger\n"
            "5. `gates` ให้โค้ดตัดสินผลตามเกณฑ์ G0–G4\n"
            "6. `agent` ให้ AI เสนอการทดลอง 1 กฎ แล้ววัดผลด้วย G4\n"
            "7. `holdout` เปิดข้อมูลที่ปิดผนึกครั้งเดียว เพื่อดูว่าผลยังอยู่ไหมกับข้อมูลที่ไม่เคยเห็น\n\n"
            "คู่มือฉบับเต็ม: `docs/EXPLAINER_TH.md` และ `docs/USAGE_TH.md`")

# ----------------------------------------------------------------------------- 1. month
with tabs[1]:
    st.markdown("**คำถาม:** ในเดือนที่เลือก หุ้นแต่ละตัวได้คะแนนเท่าไร และตัวไหนถูกซื้อ")
    how_to_read(
        "- เลือกวันสิ้นเดือน (T) ระบบใช้ข้อมูลถึงราคาปิดวันนั้นเท่านั้น แล้วซื้อขายที่ราคาเปิดวันทำการถัดไป\n"
        "- ตารางแสดงสมาชิก S&P 500 ณ วันนั้นทุกตัว รวมตัวที่ไม่มีราคาพร้อมเหตุผล\n"
        "- **Momentum (ค่าดิบ)** 0.25 = ราคาขึ้น 25% ใน 12 เดือน (ไม่นับเดือนล่าสุด); **Low Vol (ค่าดิบ)** ยิ่งใกล้ 0 ยิ่งนิ่ง\n"
        "- **กลุ่ม 1–5**: แบ่งหุ้นเป็น 5 กลุ่มเท่า ๆ กัน กลุ่ม 5 ถูกซื้อเข้าพอร์ตของสัญญาณนั้น\n"
        "- เลือกหุ้นด้านล่างเพื่อดูราคาที่ใช้คำนวณ ใช้ตรวจสูตรด้วยมือได้\n"
        "- วางเมาส์บนหัวคอลัมน์เพื่อดูคำอธิบาย")
    states = pq(run_dir / "market_state.parquet")
    dates = list(states["date"].dt.strftime("%Y-%m-%d"))
    t_str = st.selectbox("วันตัดสินใจ T (สิ้นเดือน)", dates, index=len(dates) - 1)
    t = pd.Timestamp(t_str)
    srow = states[states["date"] == t].iloc[0]
    st.markdown(f"สภาพตลาด ณ T: **{STATE_DESC.get(srow['state'], srow['state'])}** "
                f"(ความผันผวน 21 วันอยู่ที่ percentile {srow['vol_pct']:.1f} ของ 3 ปีก่อนหน้า)")
    scores = pq(run_dir / "scores.parquet", filters=[("date", "==", t)])
    uni_p = ctx.paths.processed / "universe.parquet"
    uni = pq(uni_p, filters=[("date", "==", t)]) if uni_p.exists() else pd.DataFrame(columns=["id"])
    members = uni.drop(columns=["date"], errors="ignore").merge(scores.drop(columns=["date", "priced"]), on="id", how="left")
    members["eligible"] = members["mom_eligible"].fillna(False) | members["lv_eligible"].fillna(False)
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"สมาชิกดัชนี: **{len(members)}**")
    c2.markdown(f"ใช้ได้อย่างน้อย 1 สัญญาณ: **{int(members['eligible'].sum())}**")
    c3.markdown(f"ไม่มีราคา: **{int((~members['priced'].astype(bool)).sum())}**")
    st.dataframe(members, hide_index=True, width="stretch", column_config=colcfg(members.columns),
                 alt="สมาชิกดัชนี ณ วันตัดสินใจ พร้อมสถานะราคา คะแนน อันดับ และกลุ่มที่ถูกซื้อ")
    elig_ids = members.loc[members["eligible"], "id"].tolist()
    if elig_ids:
        sym = st.selectbox("ดูรายละเอียดหุ้น", elig_ids)
        r = members.set_index("id").loc[sym]
        pdev = ctx.paths.processed / "panel_dev.parquet"
        if pdev.exists():
            px_ = pq(pdev, filters=[("id", "==", sym)], columns=["date", "adj_close", "adj_open", "close"])
            px_ = px_[px_["date"] <= t].sort_values("date").tail(253).reset_index(drop=True)
            st.markdown(f"ใช้ข้อมูลถึงราคาปิด **{t_str}** และซื้อขายที่ราคาเปิดวันทำการถัดไป")
            if len(px_) == 253:
                st.markdown(f"ราคา 21 วันก่อน T = {px_['adj_close'].iloc[-22]:.4f} ({px_['date'].iloc[-22].date()}); "
                            f"ราคา 252 วันก่อน T = {px_['adj_close'].iloc[0]:.4f} ({px_['date'].iloc[0].date()})")
            trace = pd.DataFrame([{k: r[k] for k in ("mom", "mom_n", "mom_pct", "mom_q", "in_mom_sleeve",
                                                     "lv", "lv_n", "lv_pct", "lv_q", "in_lv_sleeve")}])
            trace["in_mom_sleeve"] = trace["in_mom_sleeve"].astype(bool)
            trace["in_lv_sleeve"] = trace["in_lv_sleeve"].astype(bool)
            st.dataframe(trace, hide_index=True, column_config=colcfg(trace.columns), alt=f"สูตรของ {sym} ณ {t_str}")
            st.line_chart(px_, x="date", y="adj_close", x_label="วันที่", y_label="ราคาปรับปันผลและแตกพาร์",
                          alt=f"ราคาปรับแล้วของ {sym} ช่วง 253 วันทำการที่ใช้คำนวณ")

# ----------------------------------------------------------------------------- 2. ranking
with tabs[2]:
    st.markdown("**คำถาม:** สัญญาณจัดอันดับหุ้นได้จริงไหม — หุ้นคะแนนสูงให้ผลตอบแทนเดือนถัดไปดีกว่าหุ้นคะแนนต่ำหรือเปล่า")
    verdict_block(vs["G1_mom"])
    verdict_block(vs["G1_lv"])
    how_to_read(
        "- **IC เฉลี่ย**: บวก = อันดับถูกทาง; ในงานจริงค่าราว 0.02–0.05 ก็มีประโยชน์แล้ว\n"
        "- **ค่า t**: ประมาณ 2 ขึ้นไปแปลว่าไม่น่าเป็นโชค (เกณฑ์ G1)\n"
        "- **Q1–Q5**: ผลตอบแทนเฉลี่ยต่อเดือนของแต่ละกลุ่ม ถ้าสัญญาณดี ตัวเลขควรเพิ่มจาก Q1 ไป Q5\n"
        "- **Q5 − Q1**: ส่วนต่างกลุ่มบนกับกลุ่มล่าง; **Q5 − ตลาดเฉลี่ย**: กลุ่มบนชนะการถือทุกตัวเท่ากันแค่ไหน\n"
        "- **ตารางสภาพตลาด**: ข้อมูลไม่พอ = น้อยกว่า 24 เดือนหรือน้อยกว่า 3 ช่วง จึงยังสรุปไม่ได้\n"
        "- ช่องที่ขึ้น **None** = ไม่มีเดือนแบบนั้นในช่วงที่เลือก หรือข้อมูลน้อยเกินจะคำนวณ\n"
        "- **ActiveDD21** ใช้อธิบายเท่านั้น ไม่ได้ใช้กำหนดน้ำหนัก")
    for tb in factor_tables(m):
        show(tb)
    ic = pq(run_dir / "ic_series.parquet")
    st.markdown("**IC รายเดือน** (แท่งบวก = เดือนนั้นอันดับถูกทาง)")
    st.bar_chart(ic, x="date", y="ic", color="factor", stack=False, x_label="วันตัดสินใจ", y_label="Rank IC",
                 alt="Rank IC รายเดือนของ Momentum และ Low Vol ตลอดช่วงที่เลือก")
    fs = pq(run_dir / "factor_strength.parquet")
    st.markdown("**ความแรงเทียบกันของสองพอร์ต (RS63) และ ActiveDD21 — 12 เดือนล่าสุด**")
    st.dataframe(fs.tail(12), hide_index=True, width="stretch", column_config=colcfg(fs.columns),
                 alt="ความแรงเทียบกันและความเสียหายช่วงแพ้ตลาดของสองพอร์ต 12 รอบล่าสุด")
    lit = ctx.paths.repo / "docs" / "literature_mapping.md"
    if lit.exists():
        with st.expander("Literature mapping (Shu & Mulvey 2024)"):
            st.markdown(lit.read_text(encoding="utf-8"))
    else:
        st.caption("ยังไม่มีตาราง literature mapping (docs/literature_mapping.md มาจาก Master Spec)")

# ----------------------------------------------------------------------------- 3. methods
with tabs[3]:
    st.markdown("**คำถาม:** ปรับสัดส่วน Momentum/Low Vol ตามสภาพตลาด ดีกว่าผสมคงที่ 50/50 หลังหักต้นทุนไหม")
    verdict_block(vs["G3a"])
    verdict_block(vs["G3b"])
    how_to_read(
        "- ทุกวิธีถือหุ้นชุดเดียวกัน (กลุ่ม Q5 ของสองสัญญาณ) ต่างกันแค่สัดส่วนเงินระหว่างสองกลุ่ม\n"
        + "".join(f"- **{k}**: {v}\n" for k, v in METHOD_DESC.items())
        + "- **Sharpe สุทธิต่อปี** คือตัวหลักที่ใช้เทียบ: ผลตอบแทนเกินดอกเบี้ยต่อหน่วยความเสี่ยง หลังหักต้นทุน\n"
        "- ถ้าวิธีปรับน้ำหนักชนะ static แต่ไม่ชนะ static_matched แปลว่าที่ดีขึ้นเพราะถือ Momentum มากกว่าโดยเฉลี่ย "
        "ไม่ใช่เพราะจับจังหวะเก่ง\n"
        "- **p-value** ต่ำกว่า 0.10 และช่วงเชื่อมั่นไม่คร่อม 0 จึงนับว่าชนะจริง\n"
        "- **ต้นทุนคุ้มทุน** 0 = แพ้การถือหุ้นทุกตัวเท่ากันตั้งแต่ยังไม่หักต้นทุน")
    st.caption(f"static_matched_*: {NOT_INVESTABLE}")
    for tb in method_tables(m):
        show(tb)
    nav = pq(run_dir / "portfolio_nav.parquet", filters=[("cost_bps", "==", 7.0), ("haircut", "==", "base")])
    wide = nav.pivot(index="date", columns="method", values="nav")
    st.markdown("**มูลค่าพอร์ตหลังหักต้นทุน** (เริ่มที่ 1 ทุกวิธี)")
    st.line_chart(wide, x_label="วันที่", y_label="มูลค่าพอร์ต",
                  alt="มูลค่าพอร์ตของทุกวิธีหลังหักต้นทุนในช่วงเวลาเดียวกัน")
    if gates:
        from src.gates import explain

        with st.expander("ผล Gate แบบเต็ม (โค้ดตัดสินจาก metrics.json)"):
            for line in explain(gates):
                st.text(line)

# ----------------------------------------------------------------------------- 4. agent
with tabs[4]:
    st.markdown("**คำถาม:** ถ้า AI เสนอให้เปลี่ยนกฎ 1 ข้อ ผลดีขึ้นจริงไหม")
    verdict_block(vs["G4"])
    if ctx.agent_dir is None:
        st.info("ยังไม่มีการทดลอง: รัน `run_lab.py agent` (ใช้ `--provider anthropic` หรือ `--provider openai` สำหรับ AI จริง)")
    else:
        d = ctx.agent_dir
        if proposal.get("mock"):
            st.error("MOCK AGENT — the proposal came from config demo_default, not from an LLM"
                     + (f" ({proposal['mock_reason']})." if proposal.get("mock_reason") else ".")
                     + " ข้อเสนอนี้มาจากค่าตั้งต้น ไม่ได้มาจาก AI แต่ผล backtest ของการทดลองคำนวณจริง")
        else:
            st.info(f"เสนอโดย {proposal.get('source')}; ตรวจ memo โดย {proposal.get('reviewer')}")
        how_to_read(
            "- AI เห็นเฉพาะตารางสรุป (ไม่มีชื่อหุ้น ไม่มีวันที่ ไม่มีข้อมูล holdout) และเลือกได้เฉพาะกฎในทะเบียน\n"
            "- **hold buffer**: ถือหุ้นเดิมต่อตราบที่ยังอยู่ในอันดับบน b% เพื่อลดการซื้อขายและต้นทุน\n"
            "- ตารางเทียบ run แม่ (ก่อน) กับ run ที่เปลี่ยนกฎ (หลัง) บนข้อมูลช่วง validation เดียวกัน\n"
            "- memo ใช้ตัวเลขจาก metrics.json เท่านั้น และผู้ตรวจทำได้แค่ veto ทำให้ผ่านเกณฑ์ไม่ได้")
        exp = proposal["experiment"]
        rule = ", ".join(f"{k} = {v:g}" for k, v in exp["params"].items())
        st.markdown(f"**run แม่:** `{proposal['parent_run_id']}` · **run ทดลอง:** `{variant['run_id']}` · "
                    f"**กฎที่เปลี่ยน:** `{exp['type']}` ({rule})")
        st.markdown(f"**คำถามของ AI:** {proposal['question']}")
        st.markdown(f"**สมมติฐาน:** {proposal['hypothesis']}")
        show(agent_table(variant, ctx.validation))
        review = read_json(d / "review.json") or {}
        st.markdown(f"**ผู้ตรวจ memo:** veto = {review.get('veto')} ({review.get('reason')}) · "
                    f"**G4:** {'ผ่าน' if g4['pass'] else 'ไม่ผ่าน'}"
                    + ("" if g4["pass"] else " — ยังไม่ถึงเกณฑ์: " + "; ".join(g4["reasons"])))
        with st.expander("memo ฉบับเต็ม"):
            st.markdown((d / "memo.md").read_text(encoding="utf-8"))

# ----------------------------------------------------------------------------- E5. AI factor mining
with tab[MINING_TAB]:
    st.markdown("**คำถาม:** ถ้าให้ AI เสนอสูตรปัจจัยใหม่ มีสูตรไหนผ่านเกณฑ์ G5 ที่เข้มกว่าสัญญาณเดิมไหม")
    if mv.candidates is None:
        st.markdown(f"{BADGE[None]} **AI หาสูตรใหม่ที่ผ่าน G5 ได้ไหม?** ยังไม่มีการค้นหา")
    else:
        st.markdown(f"{BADGE[mv.n_passed > 0]} **AI หาสูตรใหม่ที่ผ่าน G5 ได้ไหม?** "
                    + (f"ได้ — ผ่าน G5 {mv.n_passed} สูตร จาก {mv.n_candidates} สูตรที่ลอง" if mv.n_passed else
                       f"ยังไม่ได้ — ลองแล้ว {mv.n_candidates} สูตร ยังไม่มีสูตรไหนผ่าน G5"))
    if mv.mock_sessions:
        st.error("MOCK MINER — formulas came from config mining.mock_expressions, not from an LLM. "
                 "รอบที่ติ๊ก MOCK ใช้สูตรตั้งต้นจาก config ไม่ได้มาจาก AI แต่ค่าสูตรและผลทดสอบคำนวณจริง")
    how_to_read(
        "- AI (Claude หรือ GPT) เสนอสูตรในภาษาสูตรจำกัด (DSL) ที่มองย้อนหลังได้อย่างเดียว เช่น `-ts_sum(ret, 21)` "
        "= ผลตอบแทน 21 วันล่าสุดติดลบ (หุ้นที่เพิ่งตก)\n"
        "- โค้ดคำนวณสูตรทุกเดือนบนช่วง **train** แล้วตัดสินด้วย **G5**: IC และ Q5 − Q1 ต้องเป็นบวกด้วย t อย่างน้อย 3, "
        "ไม่ซ้ำกับ Momentum / Low Vol / สูตรที่ผ่านก่อนหน้า (สหสัมพันธ์ไม่เกิน 0.7), ไม่มองอนาคต, ครอบคลุมหุ้น "
        "อย่างน้อย 80% และ DSR อย่างน้อย 0.95\n"
        "- **ทุกสูตรที่ลองนับใน ledger** แม้สูตรที่ผิดหรือซ้ำ ยิ่งลองมาก DSR ยิ่งเข้ม กันการลองจนเจอโชค\n"
        "- AI เห็นแค่ผลรวมช่วง train ของสูตรที่ลองแล้ว ไม่เห็นวันที่ ชื่อหุ้น หรือผลช่วง validation / holdout\n"
        "- สูตรที่ผ่าน G5 ถูกล็อกเป็น shortlist แล้วทดสอบบน validation **ครั้งเดียว** (ตารางยืนยัน)\n"
        "- ผ่าน G5 ยังไม่ใช่ข้อสรุปการลงทุน: ต้องผ่านการยืนยันและ holdout ก่อน")
    if mv.candidates is None:
        st.info("ยังไม่มีการค้นหา: รัน `run_lab.py mine run --provider mock` (หรือ `anthropic` / `openai`) หรือ "
                "`run_lab.py mine eval --expr \"-ts_sum(ret, 21)\"`. ข้อมูลจริงต้องให้คุณอนุมัติ Addendum E5 ใน "
                "prereg.md และ tag prereg-v1 ใหม่ก่อน")
    else:
        with st.container(horizontal=True):
            st.metric("สูตรที่ลองแล้ว", mv.n_candidates, border=True,
                      help="รวมสูตรที่ถูกปฏิเสธตั้งแต่ตรวจสูตร ทุกสูตรนับใน ledger และทำให้ DSR เข้มขึ้น")
            st.metric("ผ่าน G5", mv.n_passed, border=True, help="จำนวนสูตร (ไม่ซ้ำ) ที่ผ่านทุกข้อของ G5 บนช่วง train")
            st.metric("ค่า AI รวม (USD)", f"{mv.spent_usd:.3f}", border=True,
                      help="ผลรวม spent_usd จาก session.json ทุกรอบ (MOCK = 0)")
        show(mv.candidates)
        if mv.confirmations is not None:
            show(mv.confirmations)
        else:
            st.caption("ยังไม่ได้ยืนยันบน validation: รัน `run_lab.py mine confirm` (ทำได้ครั้งเดียวต่อ shortlist)")
        if mv.choices:
            expr_of = dict(mv.choices)
            sel = st.selectbox("ดู IC รายเดือนของสูตร (ช่วง train)", [h for h, _ in mv.choices],
                               format_func=lambda h: expr_of[h], key="mining_formula")
            ser = mv.series[mv.series["hash"] == sel][["date", "ic"]]
            st.bar_chart(ser, x="date", y="ic", x_label="เดือนที่ตัดสินใจ (T)", y_label="Rank IC",
                         alt=f"กราฟ Rank IC รายเดือนช่วง train ของสูตร {expr_of[sel]}")
            if sel in mv.report_dirs:
                d = mv.report_dirs[sel]
                st.caption("รายงาน Alphalens (ช่วง train, ไม่หักต้นทุน; ใช้ผลตอบแทนล่วงหน้าชุดเดียวกับระบบ)")
                with st.container(horizontal=True):
                    st.image(str(d / "ic.png"), alt="Alphalens: Rank IC รายเดือน")
                    st.image(str(d / "quantile_returns.png"), alt="Alphalens: ผลตอบแทนเฉลี่ยรายกลุ่ม")
            else:
                st.caption("สร้างรายงาน Alphalens ของสูตรนี้: `run_lab.py mine report --expr \"...\"`")
        if mv.sessions is not None:
            with st.expander("รอบการค้นหา (session) และค่าใช้จ่าย AI"):
                show(mv.sessions)

# ----------------------------------------------------------------------------- 5. holdout + glossary
if ctx.holdout_dir:
    with tab["5 · Holdout"]:
        st.markdown((ctx.holdout_dir / "summary.md").read_text(encoding="utf-8"))

with tabs[-1]:
    st.markdown("คำศัพท์ที่ใช้ในหน้านี้ (คำอธิบายเต็มอยู่ใน `docs/EXPLAINER_TH.md`)")
    st.markdown("\n".join(f"- **{term}** — {meaning}" for term, meaning in GLOSSARY))
