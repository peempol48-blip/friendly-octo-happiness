"""S&P 500 Factor Lab — read-only app (CLAUDE.md §13.2). No computation, no network, no key.

Run:  uv run streamlit run app.py
Every number on screen is read from pipeline output files (metrics.json, gates.json, *.parquet, reports/).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.app_model import (
    BANNER_EXPLAIN,
    GLOSSARY,
    HOW_IT_WORKS,
    METHOD_DESC,
    MINING_TAB,
    NOT_INVESTABLE,
    PATH_METHODS,
    PLAIN_METHOD,
    STATE_DESC,
    WHERE_TO_LOOK,
    agent_table,
    banners,
    bought_members,
    by_year_summary,
    by_year_table,
    column_spec,
    factor_tables,
    fmt_value,
    headline_table,
    load_context,
    method_tables,
    mining_view,
    month_path,
    posthoc_table,
    research_view,
    source_rows,
    verdicts,
)
from src.app_text import RESEARCH_HOWTO, RESEARCH_TAB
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


BADGE = {True: ":green-badge[:material/check: ผ่านเกณฑ์]", False: ":red-badge[:material/close: ยังไม่ผ่านเกณฑ์]",
         None: ":gray-badge[:material/schedule: ยังไม่ตัดสิน]"}
DETAIL = "ดูตัวเลขละเอียด (สำหรับผู้เชี่ยวชาญ)"


def answer_card(v: dict) -> None:
    """One gate as a plain question and answer; the numbers behind it stay folded."""
    with st.container(border=True, height="stretch"):
        st.markdown(BADGE[v["ok"]])
        st.markdown(f"**{v['plain_q']}**")
        st.markdown(v["plain_a"])
        with st.expander("หลักฐานเป็นตัวเลข"):
            st.caption(f"{v['answer']}. {v['evidence']}")


def answer_cards(keys: list[str]) -> None:
    with st.grid("auto", min_column_width=260):
        for k in keys:
            answer_card(vs[k])


def how_to_read(text: str) -> None:
    with st.expander("วิธีอ่านหน้านี้"):
        st.markdown(text)


# ----------------------------------------------------------------------------- source + banners
forced = os.environ.get("FACTOR_LAB_APP_SOURCE")
st.sidebar.markdown("**ข้อมูลที่ใช้**")
if forced in ("real", "fixture"):
    source = forced
else:
    source = st.sidebar.radio("ข้อมูลที่ใช้", ["real", "fixture"], label_visibility="collapsed", format_func=lambda s: {
        "real": "ข้อมูลจริง (หุ้น S&P 500)", "fixture": "ข้อมูลจำลอง (ใช้ทดสอบโปรแกรม)"}[s])
st.sidebar.caption("ข้อมูลจริง = ราคาหุ้นจริงจาก Yahoo Finance; ข้อมูลจำลอง = ตลาดสังเคราะห์ที่ใช้ตรวจว่าโปรแกรมทำงานถูก")
ctx = load_context(fixture=(source == "fixture"))
cfg = load_config(ctx.paths.config)
build_manifest = read_json(ctx.paths.processed / "build_manifest.json") or {}

st.title("S&P 500 Factor Lab")
st.markdown("ทดสอบว่า **กฎง่าย ๆ ในการเลือกหุ้น 2 แบบ** คือซื้อหุ้นที่ราคาขึ้นแรง (Momentum) และหุ้นที่ราคาแกว่งน้อย (Low Vol) "
            "ให้ผลดีกว่าการซื้อหุ้นทุกตัวเท่ากันไหม โดยจำลองการลงทุนย้อนหลังด้วยราคาหุ้น S&P 500 "
            "แล้วให้โค้ดตัดสินผลตามเกณฑ์ที่ประกาศไว้ก่อนเห็นผล")
if ctx.fixture:
    st.info("FIXTURE · ข้อมูลจำลอง — ตัวเลขทุกตัวในหน้านี้มาจากตลาดสังเคราะห์สำหรับทดสอบโปรแกรม ไม่ใช่ราคาจริง "
            "และไม่มีความหมายทางการลงทุน")
else:
    st.caption(f":blue-badge[ข้อมูลจริง] snapshot `{build_manifest.get('snapshot_id', '?')}` "
               f"ราคาถึง {build_manifest.get('snapshot_data_end', '?')} (ข้อมูลตั้งแต่ปี 2019 ถูกปิดผนึกเป็น holdout)")
for b in banners(ctx):
    st.warning(f"**{b}** — {BANNER_EXPLAIN.get(b, '')}", icon=":material/info:")

if ctx.validation is None or ctx.train is None:
    st.info("ยังไม่มีผล backtest ครบทั้งช่วง train และ validation: รัน `run_lab.py backtest --period train` และ "
            "`--period validation` ก่อน (ข้อมูลจริงต้องเปิด checkpoint ใน human_checks.yaml)")
    if ctx.coverage:
        st.json(ctx.coverage)
    st.stop()

def _years(p) -> str:
    return f"{p[0].year}–{p[1].year}"


views = {"validation": f"ช่วงยืนยันผล {_years(cfg.periods.validation)} (validation)",
         "train": f"ช่วงพัฒนา {_years(cfg.periods.train)} (train)"}
if not ctx.fixture:
    views["Walk-Forward"] = "Walk-Forward"
    views["AI"] = "AI"
    views["Events"] = "Events"
period = st.sidebar.radio("เลือกผลการทดสอบ", list(views), format_func=views.get, key="view", bind="query-params")
if not ctx.fixture:
    st.sidebar.caption("AI ตรวจความพร้อม · Events ตรวจเหตุการณ์และพอร์ตต่อเนื่อง")
if period == "Events" and not ctx.fixture:
    from src.app_events import show_events

    show_events(ctx.paths)
    st.stop()
if period == "AI" and not ctx.fixture:
    from src.app_readiness import show_readiness

    show_readiness(ctx, cfg)
    st.stop()
if period == "Walk-Forward" and not ctx.fixture:
    from src.app_folds import show_folds

    st.info("ดูผล E6 เลือกวิธีจัดพอร์ต 13 ปีและตรวจความพร้อมที่ [AI](?view=AI) "
            "ส่วนตารางด้านล่างเปรียบเทียบวิธีคงที่แยกทีละปี")
    show_folds(ctx, cfg)
    st.stop()
if not ctx.fixture:
    st.info("หน้านี้แสดงผลฐานที่แบ่งเวลาเพียงครั้งเดียว ดูผลฝึกและทดสอบทีละปีได้ที่ "
            "[Walk-Forward](?view=Walk-Forward) · [AI ตรวจความพร้อมและผล E6](?view=AI) · [ตรวจเหตุการณ์](?view=Events)")
m = ctx.validation if period == "validation" else ctx.train
run_dir: Path = m["_dir"]
st.sidebar.caption("ช่วงพัฒนาใช้สร้างและปรับระบบ; ช่วงยืนยันผลใช้ตรวจว่าผลยังอยู่กับข้อมูลที่ไม่ได้ใช้ปรับ. "
                   "คำตอบในหน้า เริ่มที่นี่ ตัดสินจากทั้งสองช่วง ส่วนตัวเลขและกราฟแสดงช่วงที่เลือกที่นี่")
st.sidebar.caption(f"run `{m['run_id']}` · {m['n_months']} เดือน")

gates = read_json(ctx.validation["_dir"] / "gates.json")
variant = read_json(ctx.agent_dir / "metrics.json") if ctx.agent_dir else None
g4 = read_json(ctx.agent_dir / "g4.json") if ctx.agent_dir else None
proposal = read_json(ctx.agent_dir / "proposal.json") if ctx.agent_dir else None
vs = {v["key"]: v for v in verdicts(ctx.train, ctx.validation, gates, g4, cfg, variant=variant)}
mv = mining_view(ctx.paths, cfg.data.snapshot_id)
rv = research_view(ctx.paths)
from src.data.survivorship import gate_labels  # noqa: E402

labels = gate_labels(ctx.survivorship)

names = ["เริ่มที่นี่", "ดูทีละเดือน", "กฎเลือกหุ้นได้ผลไหม", "ปรับตามตลาดช่วยไหม", "AI ลองเปลี่ยนกฎ", MINING_TAB,
         RESEARCH_TAB]
if ctx.holdout_dir:
    names.append("Holdout")
names.append("คำศัพท์")
tabs = st.tabs(names)
tab = dict(zip(names, tabs, strict=True))

# ----------------------------------------------------------------------------- start here (answer first)
with tabs[0]:
    st.subheader("คำตอบสั้น ๆ")
    answer_cards(["G0", "G1_mom", "G1_lv", "G3a", "G3b"])
    st.caption("ไม่ผ่านเกณฑ์ไม่ได้แปลว่าโปรแกรมผิด แต่แปลว่าข้อมูลยังไม่มีหลักฐานพอ ซึ่งเป็นผลการวิจัยอย่างหนึ่ง")
    if gates is None:
        st.info("ยังไม่ได้รัน gates: รัน `run_lab.py gates --latest` เพื่อให้โค้ดตัดสินผล")

    st.subheader("ถ้าลงทุนตามแต่ละวิธี เงินโตปีละเท่าไร")
    head = headline_table(m)
    with st.grid("auto", min_column_width=200):
        for _, r in head.df.iterrows():
            st.metric(r["portfolio"], fmt_value("pct", r["CAGR"]), border=True, height="stretch",
                      help=f"{r['basis']} · ลดลงหนักสุดจากจุดสูงสุด {fmt_value('pct', r['max drawdown'])} · "
                           f"Sharpe {fmt_value('num2', r['Sharpe (ann.)'])}")
    st.caption(f"ผลตอบแทนเฉลี่ยแบบทบต้นต่อปี ช่วง {m['period_start']} ถึง {m['period_end']} "
               "(วางเมาส์ที่เครื่องหมาย ? เพื่อดูว่าช่วงที่แย่ที่สุดลดลงเท่าไร)")
    nav_home = pq(run_dir / "portfolio_nav.parquet",
                  filters=[("cost_bps", "==", float(cfg.costs_bps.base)), ("haircut", "==", "base")])
    wide_home = nav_home[nav_home["method"].isin(list(PLAIN_METHOD))].pivot(index="date", columns="method", values="nav")
    wide_home = wide_home[[k for k in PLAIN_METHOD if k in wide_home.columns]].rename(columns=PLAIN_METHOD)
    st.line_chart(wide_home, x_label="วันที่", y_label="มูลค่าพอร์ต (เริ่มที่ 1)",
                  alt="มูลค่าพอร์ตของ 4 วิธีที่ลงทุนได้จริง หลังหักค่าซื้อขาย เริ่มที่ 1 ณ ต้นช่วง")
    st.caption("ทุกเส้นเริ่มที่ 1 ดอลลาร์ ณ ต้นช่วง และหักค่าซื้อขายแล้ว เส้นที่จบสูงกว่าคือวิธีที่เงินโตมากกว่าในช่วงนี้")

    st.subheader("ระบบทำงานอย่างไร")
    with st.grid("auto", min_column_width=180):
        for i, (icon, title, text) in enumerate(HOW_IT_WORKS, start=1):
            with st.container(border=True, height="stretch"):
                st.markdown(f"{icon} **{i}. {title}**")
                st.caption(text)

    st.subheader("อยากรู้ต่อ ดูแท็บไหน")
    st.markdown("\n".join(f"- {q} → แท็บ **{t}**" for q, t in WHERE_TO_LOOK))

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

    with st.expander("ส่วนไหนใช้ข้อมูลจริง ส่วนไหนจำลอง"):
        rows = source_rows(fixture=ctx.fixture, snapshot_id=build_manifest.get("snapshot_id", "?"),
                           data_end=build_manifest.get("snapshot_data_end", "?"),
                           agent_mock=bool(proposal and proposal.get("mock", True)),
                           agent_source=(proposal or {}).get("source", "ยังไม่มีการทดลอง"),
                           holdout_open=ctx.holdout_dir is not None,
                           mining_mock=(bool(mv.mock_sessions) if mv.candidates is not None else None))
        st.table(pd.DataFrame(rows).rename(columns={"part": "ส่วนของระบบ", "data": "ข้อมูลที่ใช้", "note": "หมายเหตุ"}),
                 alt="ตารางบอกว่าแต่ละส่วนของระบบใช้ข้อมูลจริงหรือข้อมูลจำลอง")

    with st.expander("ขั้นตอนการทำงานของระบบ (คำสั่งที่ใช้รัน)"):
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
    st.markdown("**คำถาม:** เดือนที่เลือก ระบบซื้อหุ้นตัวไหน และเพราะอะไร")
    st.caption("ทุกวันทำการสุดท้ายของเดือน ระบบให้คะแนนหุ้นด้วยข้อมูลถึงราคาปิดวันนั้นเท่านั้น "
               "แล้วซื้อขายที่ราคาเปิดวันทำการถัดไป")
    states = pq(run_dir / "market_state.parquet")
    dates = list(states["date"].dt.strftime("%Y-%m-%d"))
    t_str = st.selectbox("เลือกเดือน (วันทำการสุดท้ายของเดือน)", dates, index=len(dates) - 1)
    t = pd.Timestamp(t_str)
    srow = states[states["date"] == t].iloc[0]
    scores = pq(run_dir / "scores.parquet", filters=[("date", "==", t)])
    uni_p = ctx.paths.processed / "universe.parquet"
    uni = pq(uni_p, filters=[("date", "==", t)]) if uni_p.exists() else pd.DataFrame(columns=["id"])
    members = uni.drop(columns=["date"], errors="ignore").merge(scores.drop(columns=["date", "priced"]), on="id", how="left")
    members["eligible"] = members["mom_eligible"].fillna(False) | members["lv_eligible"].fillna(False)
    bought = bought_members(members)
    st.markdown(f"สภาพตลาดเดือนนี้: **{STATE_DESC.get(srow['state'], srow['state'])}**",
                help=f"ขาขึ้นหรือขาลง = ดัชนีอยู่เหนือหรือใต้ค่าเฉลี่ย {cfg.market_state.trend_sma} วัน; "
                     f"ความผันผวน {cfg.market_state.vol_window} วันเดือนนี้อยู่ที่ percentile {srow['vol_pct']:.1f} "
                     f"ของช่วงก่อนหน้า (ตั้งแต่ {cfg.market_state.stress_pct:g} ขึ้นไปนับว่าผันผวนสูง)")

    # ---- one path: month -> stock -> method -> data, score, reason, weight, trades, next month
    st.markdown("#### ตามรอยหุ้น 1 ตัว ตั้งแต่ข้อมูลจนถึงผลเดือนถัดไป")
    ids_all = members["id"].tolist()
    default_id = "AAPL" if "AAPL" in ids_all else (bought["id"].iloc[0] if len(bought) else ids_all[0])
    with st.container(horizontal=True, vertical_alignment="bottom"):
        sid = st.selectbox("เลือกหุ้น", ids_all, index=ids_all.index(default_id), key="path_stock")
        method = st.segmented_control("วิธีผสม", list(PATH_METHODS), default="static", key="path_method",
                                      format_func=lambda x: f"{PLAIN_METHOD.get(x, x)} ({x})") or "static"
    if not all((run_dir / f).exists() for f in ("w_mom.parquet", "stock_returns.parquet")):
        st.info("run นี้ไม่มีไฟล์ตามรอย: รัน `uv run python run_lab.py breakdown` แล้วรีเฟรชหน้านี้ ถ้ายังไม่มี "
                "แปลว่า run นี้ใช้ข้อมูลชุดเก่า ให้รัน start_lab.bat แล้วเลือกข้อ 3")
    else:
        mp_ = month_path(ctx.paths, run_dir, t, sid, method, cfg)
        pct = lambda v: "n/a" if v is None else f"{v:.2%}"  # noqa: E731
        num = lambda v, f=".4f": "n/a" if v is None else format(v, f)  # noqa: E731
        st.caption(f"run `{mp_['run_id']}` · ช่วง {mp_['period']} · หุ้น {sid} · วิธี {method}")
        with st.container(border=True):
            st.markdown("**1 · ข้อมูลที่ใช้**")
            dd = mp_["data"]
            st.markdown(
                f"- ใช้ข้อมูลถึงราคาปิด **{mp_['cutoff'].date()}** (วันตัดสินใจ T) และซื้อขายที่ราคาเปิด "
                f"**{mp_['trade_date'].date() if mp_['trade_date'] is not None else 'n/a'}**\n"
                f"- ราคาปรับแล้ว 21 วันทำการก่อน T: {num(dd['p_t21'])}"
                + (f" ({dd['p_t21_date'].date()})" if dd["p_t21_date"] is not None else "")
                + f" · 252 วันทำการก่อน T: {num(dd['p_t252'])}"
                + (f" ({dd['p_t252_date'].date()})" if dd["p_t252_date"] is not None else "")
                + f"\n- ดัชนีปิด {num(mp_['close'], '.2f')} เทียบเส้นเฉลี่ย 200 วัน {num(mp_['sma200'], '.2f')}, "
                f"ความผันผวน percentile {num(mp_['vol_pct'], '.1f')} → สภาพตลาด "
                f"**{STATE_DESC.get(mp_['state'], mp_['state'])}**")
        with st.container(border=True):
            st.markdown("**2 · คะแนน**")
            sc_ = mp_["score"]
            if sc_:
                srow_df = pd.DataFrame([{k: sc_.get(k) for k in ("mom", "mom_pct", "mom_q", "hold_mom",
                                                                 "lv", "lv_pct", "lv_q", "hold_lv")}])
                for c_ in ("hold_mom", "hold_lv"):
                    srow_df[c_] = srow_df[c_].fillna(False).astype(bool)
                st.dataframe(srow_df, hide_index=True, column_config=colcfg(srow_df.columns),
                             alt=f"คะแนนของ {sid} ณ {mp_['cutoff'].date()}")
            else:
                st.markdown("ไม่มีคะแนน (ไม่มีราคา ณ วันนั้น)")
        with st.container(border=True):
            st.markdown("**3 · เหตุผลที่เลือกหรือไม่เลือก**")
            st.markdown("\n".join(f"- {x}" for x in mp_["reason"].split("\n")))
        with st.container(border=True):
            st.markdown("**4 · น้ำหนักเป้าหมาย**")
            st.markdown("\n".join(f"- {x}" for x in mp_["weight_reason"].split("\n")))
            st.metric("น้ำหนักเป้าหมายในพอร์ต", f"{mp_['target_weight']:.4%}",
                      help="อ่านจาก targets.parquet ของ run นี้ (น้ำหนักรวมทุกหุ้นของวิธีนี้ = 100%)")
        with st.container(border=True):
            st.markdown("**5 · รายการซื้อขาย**")
            if len(mp_["trades"]):
                st.dataframe(mp_["trades"], hide_index=True, alt=f"รายการซื้อขาย {sid} วิธี {method} ในเดือนนี้",
                             column_config={
                                 "date": st.column_config.DateColumn("วันที่ซื้อขาย", format="YYYY-MM-DD"),
                                 "side": st.column_config.TextColumn("ซื้อ/ขาย", help="buy = ซื้อ, sell = ขาย"),
                                 "notional": st.column_config.NumberColumn(
                                     "มูลค่า", format="%.6f", help="มูลค่าที่ซื้อขาย หน่วยเดียวกับมูลค่าพอร์ต (เริ่มต้น = 1)"),
                                 "price": st.column_config.NumberColumn("ราคาเปิดปรับแล้ว", format="%.4f"),
                                 "cost": st.column_config.NumberColumn(
                                     "ค่าซื้อขาย", format="%.8f",
                                     help=f"{mp_['cost_bps']:g} bps ต่อข้างของมูลค่าที่ซื้อขาย")})
            else:
                st.markdown("ไม่มีการซื้อขายหุ้นนี้ในเดือนนี้ด้วยวิธีนี้")
        with st.container(border=True):
            st.markdown("**6 · ผลเดือนถัดไป** (ถือถึงราคาเปิดหลังสิ้นเดือน "
                        f"{mp_['month_end'].date()})")
            with st.container(horizontal=True):
                st.metric(f"หุ้น {sid}", pct(mp_["stock_ret"]), border=True,
                          help="ราคาเปิดวันซื้อ ถึงราคาเปิดหลังสิ้นเดือนถัดไป (stock_returns.parquet)")
                st.metric(f"พอร์ตวิธี {method}", pct(mp_["method_ret"]), border=True,
                          help=f"ผลตอบแทนทั้งพอร์ตเดือนนั้น หลังหักต้นทุน {mp_['cost_bps']:g} bps (monthly_returns.parquet)")
                st.metric("ตลาดเฉลี่ย (EW)", pct(mp_["ew_ret"]), border=True,
                          help="ถือหุ้นทุกตัวที่ให้คะแนนได้เท่ากัน (quintile_returns.parquet)")
        st.markdown("#### ผลทั้งช่วงตอบคำถามวิจัยได้แค่ไหน")
        answer_cards(["G1_mom", "G1_lv", "G3a", "G3b"])
        yb_ = by_year_table(ctx.train["_dir"], ctx.validation["_dir"])
        if yb_ is not None:
            for line in by_year_summary(yb_):
                st.caption(line)
        st.markdown("หุ้นหนึ่งตัวในเดือนเดียวบอกได้แค่ว่าระบบทำงานถูกตามกฎ ส่วนคำตอบของงานวิจัยมาจากทุกเดือนรวมกัน "
                    "ซึ่งตอนนี้ยังไม่ผ่านเกณฑ์ที่ประกาศไว้ล่วงหน้า และผลแต่ละปีสลับบวกลบ")
    st.markdown("#### หุ้นทั้งหมดเดือนนี้")
    with st.grid("auto", min_column_width=180):
        st.metric("หุ้นในดัชนี", len(members), border=True, height="stretch",
                  help=f"ไม่มีราคา {int((~members['priced'].astype(bool)).sum())} ตัว (ดูเหตุผลในตัวเลขละเอียด)")
        st.metric("มีข้อมูลพอให้คะแนน", int(members["eligible"].sum()), border=True, height="stretch",
                  help="ให้คะแนนได้อย่างน้อย 1 กฎ")
        st.metric("ถูกซื้อเดือนนี้", len(bought), border=True, height="stretch",
                  help="อยู่ในกลุ่มคะแนนสูงสุด 20% ของกฎใดกฎหนึ่ง หุ้นตัวเดียวอาจอยู่ทั้งสองกลุ่ม")
    st.markdown("**หุ้นที่ถูกซื้อเดือนนี้**")
    st.dataframe(bought, hide_index=True, width="stretch", column_config=colcfg(bought.columns),
                 alt="หุ้นที่ถูกซื้อ ณ เดือนที่เลือก พร้อมคะแนนของแต่ละกฎและกลุ่มที่ซื้อ")
    how_to_read(
        "- **Momentum (ค่าดิบ)** 0.25 = ราคาขึ้น 25% ใน 12 เดือน (ไม่นับเดือนล่าสุด); **Low Vol (ค่าดิบ)** ยิ่งใกล้ 0 ยิ่งนิ่ง\n"
        "- **อันดับ (percentile)** 100 = คะแนนดีที่สุดในหุ้นที่ให้คะแนนได้เดือนนั้น\n"
        "- **กลุ่ม 1–5**: แบ่งหุ้นเป็น 5 กลุ่มเท่า ๆ กัน กลุ่ม 5 ถูกซื้อเข้าพอร์ตของกฎนั้น\n"
        "- ตัวเลขละเอียดด้านล่างมีสมาชิกดัชนีทุกตัว รวมตัวที่ไม่มีราคาพร้อมเหตุผล และใช้ตามรอยการคำนวณหุ้นรายตัวได้\n"
        "- วางเมาส์บนหัวคอลัมน์เพื่อดูคำอธิบาย")
    with st.expander(DETAIL):
        st.markdown("**สมาชิกดัชนีทุกตัว ณ เดือนนี้**")
        st.dataframe(members, hide_index=True, width="stretch", column_config=colcfg(members.columns),
                     alt="สมาชิกดัชนี ณ วันตัดสินใจ พร้อมสถานะราคา คะแนน อันดับ และกลุ่มที่ถูกซื้อ")
        elig_ids = members.loc[members["eligible"], "id"].tolist()
        if elig_ids:
            sym = st.selectbox("ตามรอยการคำนวณของหุ้น", elig_ids)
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
    st.markdown("**คำถาม:** หุ้นที่ได้คะแนนสูง ให้ผลตอบแทนเดือนถัดไปดีกว่าหุ้นที่ได้คะแนนต่ำไหม")
    answer_cards(["G1_mom", "G1_lv"])
    if labels["G1"]:
        st.caption(f":orange-badge[ป้ายกำกับผล G1] {labels['G1']}")
    ftables = factor_tables(m)
    quint = next(tb for tb in ftables if tb.key == "quintiles").df
    q_long = quint.melt(id_vars="factor", value_vars=[f"Q{i}" for i in range(1, 6)], var_name="กลุ่ม",
                        value_name="ผลตอบแทน").rename(columns={"factor": "กฎ"})
    st.markdown("**ผลตอบแทนเฉลี่ยต่อเดือนของหุ้นแต่ละกลุ่ม** (Q1 = คะแนนต่ำสุด, Q5 = คะแนนสูงสุด)")
    st.altair_chart(
        alt.Chart(q_long).mark_bar().encode(
            x=alt.X("กลุ่ม:N", title="กลุ่มคะแนน", axis=alt.Axis(labelAngle=0)), xOffset="กฎ:N",
            y=alt.Y("ผลตอบแทน:Q", title="ผลตอบแทนเฉลี่ยต่อเดือน", axis=alt.Axis(format="%")),
            color=alt.Color("กฎ:N", title="กฎ"),
            tooltip=["กฎ:N", "กลุ่ม:N", alt.Tooltip("ผลตอบแทน:Q", format=".2%")]),
        height=320, alt="ผลตอบแทนเฉลี่ยต่อเดือนของหุ้นกลุ่ม Q1 ถึง Q5 ของแต่ละกฎ")
    st.caption("ถ้ากฎใช้ได้ แท่งควรสูงขึ้นจาก Q1 ไป Q5 และ Q5 ควรสูงกว่า Q1 อย่างชัดเจน")
    yb = by_year_table(ctx.train["_dir"], ctx.validation["_dir"])
    if yb is not None:
        st.markdown("**ผลแต่ละปี** (train และ validation รวมกัน ไม่ขึ้นกับช่วงที่เลือกในแถบข้าง)")
        yl = yb.df.melt(id_vars=["period", "year"], value_vars=["yr_mom_ic", "yr_lv_ic"], var_name="กฎ",
                        value_name="IC").replace({"กฎ": {"yr_mom_ic": "Momentum", "yr_lv_ic": "Low Vol"}})
        st.altair_chart(
            alt.Chart(yl).mark_bar().encode(
                x=alt.X("year:O", title="ปี", axis=alt.Axis(labelAngle=0)), xOffset="กฎ:N",
                y=alt.Y("IC:Q", title="Rank IC เฉลี่ยของปี"), color=alt.Color("กฎ:N", title="กฎ"),
                tooltip=["period:N", "year:O", "กฎ:N", alt.Tooltip("IC:Q", format=".3f")]),
            height=280, alt="Rank IC เฉลี่ยรายปีของ Momentum และ Low Vol ช่วง train และ validation")
        for line in by_year_summary(yb):
            st.caption(line)
        st.caption("แท่งที่สลับบวกลบแทบทุกปีแปลว่าสัญญาณไม่สม่ำเสมอ ผลรวมทั้งช่วงจึงขึ้นกับว่าช่วงนั้นมีปีแบบไหนมาก "
                   "และ train กับ validation มีสภาพตลาดต่างกันมาก (ดูคอลัมน์เดือนขาลง)")
        with st.expander("ตารางรายปี"):
            show(yb)
    how_to_read(
        "- **IC เฉลี่ย**: บวก = อันดับถูกทาง; ในงานจริงค่าราว 0.02–0.05 ก็มีประโยชน์แล้ว\n"
        "- **ค่า t**: ประมาณ 2 ขึ้นไปแปลว่าไม่น่าเป็นโชค (เกณฑ์ G1)\n"
        "- **Q1–Q5**: ผลตอบแทนเฉลี่ยต่อเดือนของแต่ละกลุ่ม ถ้าสัญญาณดี ตัวเลขควรเพิ่มจาก Q1 ไป Q5\n"
        "- **Q5 − Q1**: ส่วนต่างกลุ่มบนกับกลุ่มล่าง; **Q5 − ตลาดเฉลี่ย**: กลุ่มบนชนะการถือทุกตัวเท่ากันแค่ไหน\n"
        "- **ตารางสภาพตลาด**: ข้อมูลไม่พอ = น้อยกว่า 24 เดือนหรือน้อยกว่า 3 ช่วง จึงยังสรุปไม่ได้\n"
        "- ช่องที่ขึ้น **None** = ไม่มีเดือนแบบนั้นในช่วงที่เลือก หรือข้อมูลน้อยเกินจะคำนวณ\n"
        "- **ActiveDD21** ใช้อธิบายเท่านั้น ไม่ได้ใช้กำหนดน้ำหนัก")
    with st.expander(DETAIL):
        for tb in ftables:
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
    st.markdown("**คำถาม:** ปรับสัดส่วนเงินระหว่างสองกลุ่มตามสภาพตลาด ดีกว่าแบ่งครึ่งตายตัวไหม หลังหักค่าซื้อขาย")
    answer_cards(["G3a", "G3b"])
    nav = pq(run_dir / "portfolio_nav.parquet",
             filters=[("cost_bps", "==", float(cfg.costs_bps.base)), ("haircut", "==", "base")])
    wide = nav.pivot(index="date", columns="method", values="nav").rename(columns=PLAIN_METHOD)
    st.markdown("**มูลค่าพอร์ตหลังหักค่าซื้อขาย** (เริ่มที่ 1 ทุกวิธี)")
    st.line_chart(wide, x_label="วันที่", y_label="มูลค่าพอร์ต",
                  alt="มูลค่าพอร์ตของทุกวิธีหลังหักต้นทุนในช่วงเวลาเดียวกัน")
    st.caption(f"เส้น static_matched_*: {NOT_INVESTABLE}")
    how_to_read(
        "- ทุกวิธีถือหุ้นชุดเดียวกัน (กลุ่ม Q5 ของสองสัญญาณ) ต่างกันแค่สัดส่วนเงินระหว่างสองกลุ่ม\n"
        + "".join(f"- **{k}**: {v}\n" for k, v in METHOD_DESC.items())
        + "- **Sharpe สุทธิต่อปี** คือตัวหลักที่ใช้เทียบ: ผลตอบแทนเกินดอกเบี้ยต่อหน่วยความเสี่ยง หลังหักต้นทุน\n"
        "- ถ้าวิธีปรับน้ำหนักชนะ static แต่ไม่ชนะ static_matched แปลว่าที่ดีขึ้นเพราะถือ Momentum มากกว่าโดยเฉลี่ย "
        "ไม่ใช่เพราะจับจังหวะเก่ง\n"
        "- **p-value** ต่ำกว่า 0.10 และช่วงเชื่อมั่นไม่คร่อม 0 จึงนับว่าชนะจริง\n"
        "- **ต้นทุนคุ้มทุน** 0 = แพ้การถือหุ้นทุกตัวเท่ากันตั้งแต่ยังไม่หักต้นทุน")
    with st.expander(DETAIL):
        st.caption(f"static_matched_*: {NOT_INVESTABLE}")
        for tb in method_tables(m):
            show(tb)
    if gates:
        from src.gates import explain

        with st.expander("ผล Gate แบบเต็ม (โค้ดตัดสินจาก metrics.json)"):
            for line in explain(gates):
                st.text(line)
    pt = posthoc_table(ctx.validation["_dir"])
    if pt is not None:
        with st.expander("ตัวเลขประกอบ (คิดเพิ่มหลังเห็นผล ไม่ใช่เกณฑ์)"):
            st.caption("คิดเพิ่มหลังเห็นผล baseline แล้ว จึงไม่ใช้ตัดสินผ่านหรือไม่ผ่าน เกณฑ์ G3b เดิมและผลของมันไม่เปลี่ยน. "
                       "PSR ของส่วนต่าง = ความน่าจะเป็นที่วิธีปรับน้ำหนักดีกว่า static จริง (ยังไม่ปรับการลองหลายครั้ง); "
                       "เกณฑ์ DSR ของ G3b วัด Sharpe ของพอร์ตทั้งก้อน ไม่ใช่ส่วนต่างนี้")
            show(pt)

# ----------------------------------------------------------------------------- 4. agent
with tabs[4]:
    st.markdown("**คำถาม:** ถ้า AI เสนอให้เปลี่ยนกฎ 1 ข้อ ผลดีขึ้นจริงไหม")
    answer_cards(["G4"])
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
        st.markdown(f"**คำถามของ AI:** {proposal['question']}")
        st.markdown(f"**สมมติฐาน:** {proposal['hypothesis']}")
        how_to_read(
            "- AI เห็นเฉพาะตารางสรุป (ไม่มีชื่อหุ้น ไม่มีวันที่ ไม่มีข้อมูล holdout) และเลือกได้เฉพาะกฎในทะเบียน\n"
            "- **hold buffer**: ถือหุ้นเดิมต่อตราบที่ยังอยู่ในอันดับบน b% เพื่อลดการซื้อขายและต้นทุน\n"
            "- ตารางเทียบ run แม่ (ก่อน) กับ run ที่เปลี่ยนกฎ (หลัง) บนข้อมูลช่วง validation เดียวกัน\n"
            "- memo ใช้ตัวเลขจาก metrics.json เท่านั้น และผู้ตรวจทำได้แค่ veto ทำให้ผ่านเกณฑ์ไม่ได้")
        with st.expander(DETAIL):
            exp = proposal["experiment"]
            rule = ", ".join(f"{k} = {v:g}" for k, v in exp["params"].items())
            st.markdown(f"**run แม่:** `{proposal['parent_run_id']}` · **run ทดลอง:** `{variant['run_id']}` · "
                        f"**กฎที่เปลี่ยน:** `{exp['type']}` ({rule})")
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
    if labels["G5"]:
        st.caption(f":orange-badge[ป้ายกำกับผล G5] {labels['G5']}")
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
        with st.expander(DETAIL):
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
                st.markdown("**รอบการค้นหา (session) และค่าใช้จ่าย AI**")
                show(mv.sessions)

# ----------------------------------------------------------------------------- E7. research loop
with tab[RESEARCH_TAB]:
    st.markdown("**คำถาม:** ถ้าให้ agent วนรอบ ตั้งสมมติฐาน เขียนสูตร ให้โค้ดตัดสิน แล้วเรียนรู้จากผล จะได้อะไรบ้าง")
    if rv.session is None:
        st.info(RESEARCH_HOWTO)
    else:
        ss = rv.session
        mine_d = (ss["steps"].get("mine") or {}).get("detail") or {}
        done = all((ss["steps"].get(n) or {}).get("status") in ("done", "skipped") for n in rv.steps.df["step"])
        run_badge = ":green-badge[:material/check: รันครบ]" if done else ":gray-badge[:material/schedule: ยังไม่ครบ]"
        st.markdown(f"{run_badge} **วงจรวิจัยรอบล่าสุด** `{ss['session_id']}` "
                    + ("รันครบทุกขั้น" if done else "ยังไม่ครบทุกขั้น (รันต่อด้วย `run_lab.py research --resume latest`)"))
        if rv.mock:
            st.error(f"MOCK — วงจรวิจัยรอบนี้ใช้ตัวจำลองแทน AI ทุกบทบาท ไม่ได้เรียก LLM ({ss.get('why_mock', '')}) "
                     "แต่ค่าสูตรและผลทดสอบคำนวณจริง")
        else:
            st.caption(f"ผู้เสนอ {ss.get('proposer')} · ผู้วิจารณ์ {ss.get('critic')} · ผู้สรุป {ss.get('analyst')}")
        how_to_read(
            "- วงจรมี 7 ขั้นเรียงตายตัว: ตรวจข้อมูล → baseline → วนรอบค้นหาสูตร → สูตรสุ่มเทียบ → ยืนยันบน validation → "
            "walk-forward → รายงาน\n"
            "- ในแต่ละรอบ **ผู้เสนอ** เสนอสูตรตามตระกูลแนวคิดของรอบ **ผู้วิจารณ์** ยับยั้งได้อย่างเดียว (ก่อนทดสอบ) "
            "**โค้ด** คำนวณและตัดสินด้วย G5 แล้ว **ผู้สรุป** เขียนบทเรียนส่งให้รอบถัดไป\n"
            "- สูตรที่ถูกยับยั้งไม่ได้แตะข้อมูล จึงไม่นับเป็น trial; สูตรที่ทดสอบทุกตัวนับใน ledger\n"
            "- ทุกบทบาทเห็นแค่ผลรวมช่วง train ไม่เห็นวันที่ ชื่อหุ้น หรือผลช่วง validation / holdout\n"
            "- ขั้นที่เสร็จแล้วไม่ถูกรันซ้ำ การรันต่อจึงไม่เพิ่ม trial ของงานที่เสร็จ")
        with st.container(horizontal=True):
            st.metric("รอบที่ทำ", mine_d.get("rounds_done", ss.get("rounds_done", 0)), border=True,
                      help="จำนวนรอบค้นหาที่ทำใน session นี้ (state.json)")
            st.metric("สูตรที่ทดสอบ", mine_d.get("n_candidates", 0), border=True,
                      help="สูตรที่ส่งให้ระบบคำนวณ ทุกสูตรนับเป็น trial ใน ledger")
            st.metric("ผ่าน G5", mine_d.get("n_passed", 0), border=True, help="สูตรที่ผ่านทุกข้อของ G5 บนช่วง train")
            st.metric("ถูกยับยั้งก่อนทดสอบ", mine_d.get("n_vetoed", ss.get("n_vetoed", 0)), border=True,
                      help="สูตรที่ผู้วิจารณ์ยับยั้ง ไม่ถูกคำนวณ และไม่นับเป็น trial")
        show(rv.steps)
        show(rv.timeline)
        if rv.lessons.strip():
            st.markdown("**บทเรียนที่ผู้สรุปเขียนหลังแต่ละรอบ**")
            st.markdown(rv.lessons)
        if rv.report_md:
            with st.expander("รายงานวิจัยฉบับเต็ม (ภาษาอังกฤษ ทุกตัวเลขมาจากไฟล์ผล)"):
                st.markdown(rv.report_md)

# ----------------------------------------------------------------------------- 5. holdout + glossary
if ctx.holdout_dir:
    with tab["Holdout"]:
        st.markdown((ctx.holdout_dir / "summary.md").read_text(encoding="utf-8"))

with tabs[-1]:
    st.markdown("คำศัพท์ที่ใช้ในหน้านี้ (คำอธิบายเต็มอยู่ใน `docs/EXPLAINER_TH.md`)")
    st.markdown("\n".join(f"- **{term}** — {meaning}" for term, meaning in GLOSSARY))
