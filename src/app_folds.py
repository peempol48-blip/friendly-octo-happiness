"""Verified, read-only exploratory annual portfolio and rank diagnostics."""

import json
from io import BytesIO

import pandas as pd
import streamlit as st

from src.app_text import PLAIN_METHOD, STATE_DESC
from src.config import config_hash
from src.manifest import sha256_file


def load_folds(ctx, cfg):
    from hashlib import sha256

    root = ctx.paths.reports / "lab_check"
    status = json.loads((root / "status.json").read_text(encoding="utf8"))
    if (ctx.fixture or ctx.data_stale or not status.get("viewing_ready")
            or status["config_hash"] != config_hash(cfg)
            or status["build"] != sha256_file(ctx.paths.processed / "build_manifest.json")
            or status["runs"]["train"]["run_id"] != ctx.train["run_id"]
            or status["runs"]["validation"]["run_id"] != ctx.validation["run_id"]):
        raise ValueError("Stale report")
    if sha256_file(root / "status.json") != (root / "status.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Report checksum mismatch")
    tables = []
    for name in ("portfolio_folds", "portfolio_months", "annual", "walk_forward"):
        data = (root / f"{name}.csv").read_bytes()
        if sha256(data).hexdigest() != status["hashes"][name]:
            raise ValueError("Changed data")
        tables.append(pd.read_csv(BytesIO(data)))
    annual, months, ic, predictions = tables
    years = sorted(annual.year.unique())
    if (not years or len(years) != status["annual_folds"] or years != list(range(years[0], years[-1] + 1))
            or years[-1] >= cfg.holdout_start.year or set(annual.method) != set(PLAIN_METHOD)
            or len(annual) != len(years) * 4 or annual.duplicated(["year", "method"]).any()
            or not annual.test_months.eq(12).all() or len(months) != len(annual) * 12
            or not months.groupby(["year", "method"]).size().eq(12).all()
            or months.duplicated(["holding", "method"]).any()
            or sorted(ic.year.unique()) != years or sorted(predictions.year.unique()) != years):
        raise ValueError("Incomplete years")
    return status, annual, months, ic, predictions


def percent(x):
    return "—" if pd.isna(x) else f"{x:+.2%}"


def show_folds(ctx, cfg):
    try:
        status, annual, months, ic, predictions = load_folds(ctx, cfg)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        st.warning("ยังไม่มีรายงานที่ตรวจผ่านตรงกับผลฐานคู่นี้ หรือกำลังสร้างรายงาน "
                   "รอให้ CHECK_AND_VIEW.bat ทำงานเสร็จแล้วโหลดหน้าใหม่")
        return
    years = sorted(annual.year.unique())
    st.header(f"Walk-Forward · {len(years)} รอบรายปี")
    st.write("แต่ละแถวเป็นหนึ่งรอบ ใช้ประวัติตั้งแต่ปี 2002 ถึงสิ้นปีก่อนหน้า แล้วทดสอบ 12 เดือนถัดไป "
             "ทั้ง 4 วิธียังคงใช้กฎเดิม สิ่งที่ฝึกใหม่ทุกปีคือค่าเฉลี่ยผลตอบแทนแยกตามไตรมาสและภาวะตลาด")
    st.caption("ผลสำรวจย้อนหลัง · 2007–2010 อยู่ใน Train เดิม ส่วน 2011–2018 เคยใช้ยืนยันผลแล้ว "
               "ไม่ได้ทดสอบ Holdout หรือคัดเลือกวิธีลงทุนตามเกณฑ์ E6")
    st.sidebar.caption("ตารางนี้ใช้ทั้งสองช่วงของผลฐาน แยกจากคำตัดสินในหน้าเริ่มที่นี่")
    st.sidebar.caption(f"Train · {ctx.train['run_id']}  \nValidation · {ctx.validation['run_id']}")
    method = st.selectbox("วิธีแบ่งพอร์ต", list(PLAIN_METHOD), format_func=PLAIN_METHOD.get, key="wf_method")
    subset = annual[annual.method == method].sort_values("year")
    table = pd.DataFrame({
        "ปีทดสอบ": subset.year.astype(str),
        "ช่วง Train": subset.train_start.str[:4] + "–" + subset.train_end.str[:4],
        "เดือนฝึก": subset.train_months, "Train ต่อปี": subset.train_cagr.map(percent),
        "Test สุทธิ": subset.test_return.map(percent), "50/50 สุทธิ": subset.static_return.map(percent),
        "ลดลงสูงสุด": subset.max_drawdown.map(percent), "เดือนขาลง": subset.down,
        "เดือนที่เทียบได้": subset.matched,
    })
    st.dataframe(table, height="content", hide_index=True, alt="ผลพอร์ตสุทธิแยกตามรอบที่ฝึกและปีที่ทดสอบ")
    st.caption(f"Train เป็นผลทบต้นต่อปี ส่วน Test เป็นผลรวมปีเดียว หลังหักต้นทุน {status['cost_bps']} bps "
               "ทุกช่วงเริ่มจากเงินสดใหม่ จึงนำไปต่อเป็นพอร์ตเดียวไม่ได้โดยตรง "
               "50/50 คือวิธีอ้างอิง หากเลือกวิธีนี้สองคอลัมน์จะเท่ากัน")
    year = st.selectbox("เจาะดูปีทดสอบ", years, key="wf_year")
    row = subset[subset.year == year].iloc[0]
    st.subheader(f"Train {row.train_start} ถึง {row.train_end}  →  Test ปี {year}")
    st.write(f"ปีนี้มีตลาดขาลง {row.down} เดือน และมีประวัติไตรมาสกับภาวะตลาดเดียวกันพอเทียบ {row.matched}/12 เดือน")
    detail = months[(months.year == year) & (months.method == method)]
    st.dataframe(pd.DataFrame({
        "วันตัดสินใจ": detail.decision, "สิ้นเดือนถือ": detail.holding, "ไตรมาส": detail.quarter.map("Q{}".format),
        "ภาวะที่รู้": detail.state.map(STATE_DESC), "เดือนในอดีต": detail.train_n,
        "คาดรวม": detail.unconditional.map(percent), "คาดแยกกลุ่ม": detail.conditional.map(percent),
        "ผลจริงสุทธิ": detail.net.map(percent), "50/50": detail.static.map(percent),
    }), hide_index=True, height="content", alt="ประมาณการก่อนถือเทียบผลรายเดือนจำลอง")
    st.caption("คาดรวมใช้ทุกเดือนใน Train คาดแยกกลุ่มใช้เฉพาะไตรมาสและภาวะตลาดเดียวกันที่ทราบก่อนถือ "
               "ถ้ามีน้อยกว่า 3 เดือนแสดงขีดและข้ามการวัดความคลาดเคลื่อน ค่าเหล่านี้ไม่ได้กำหนดคำสั่งซื้อ")
    if pd.notna(row.mae):
        st.write(f"ความคลาดเคลื่อนเฉลี่ยในเดือนที่เทียบได้ · คาดรวม {row.baseline_mae*100:.2f} จุดเปอร์เซ็นต์ "
                 f"· คาดแยกกลุ่ม {row.mae*100:.2f} จุดเปอร์เซ็นต์ · ค่ายิ่งต่ำยิ่งแม่น")
    with st.expander("ดู Rank IC แยกจากผลตอบแทนพอร์ต"):
        st.write("Rank IC วัดว่าอันดับคะแนนหุ้นสอดคล้องกับอันดับผลตอบแทนจากเปิดวันแรกถึงปิดสิ้นเดือนแค่ไหน "
                 "ค่าใกล้ศูนย์แสดงว่าความสัมพันธ์น้อย ค่าติดลบหมายถึงอันดับสวนทางกัน")
        ranks = ic[ic.year == year]
        st.dataframe(ranks[["factor", "mean_ic", "scored", "baseline_mae", "mae"]].rename(columns={
            "factor": "สูตร", "mean_ic": "IC เฉลี่ย", "scored": "เดือนที่เทียบได้",
            "baseline_mae": "MAE รวม", "mae": "MAE แยกกลุ่ม"}),
            hide_index=True, alt="IC เฉลี่ยและความคลาดเคลื่อนของสองสูตร")
        values = predictions[predictions.year == year].pivot(index="holding", columns="factor", values="actual")
        st.dataframe(values.rename(columns={"mom": "Momentum", "lv": "Low Vol"}).rename_axis("สิ้นเดือน"),
                     height="content", alt="Rank IC รายเดือนของทั้งสองสูตร")
    st.caption("เมื่อราคาหายใช้ราคาล่าสุดโดยไม่บังคับขายจากข้อมูลที่รู้ภายหลัง หุ้นที่หายจากฐานข้อมูลยังทำให้ผลเอนเอียงได้")
