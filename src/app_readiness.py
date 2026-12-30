"""Thai read-only readiness page for the latest verified pair."""

import pandas as pd
import streamlit as st

from src.app_text import PLAIN_METHOD
from tools.readiness_ai import load_verified


def show_readiness(ctx, cfg):
    st.header("AI ตรวจความพร้อม")
    try:
        status = load_verified(ctx, cfg)
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        st.error("ยังยืนยันความพร้อมไม่ได้ ข้อมูล ผลตรวจ หรือสิทธิ์เปลี่ยนไป "
                 "หากกำลังตรวจให้รอจนเสร็จ หรือรัน CHECK_AND_VIEW.bat แล้วโหลดหน้าใหม่")
        return
    ai = status["ai"]
    wf = ai["e6"]
    tr, va = (status["periods"][k] for k in ("train", "validation"))
    st.caption(f"ตรวจเมื่อ {status['time']} · {ctx.train['run_id']} / {ctx.validation['run_id']}")
    verdict = {"blocked": "ยังไม่ผ่าน", "review": "รอตรวจซ้ำ", "checks_passed": "ผ่านรายการตรวจ"}
    with st.grid("auto", min_column_width=190):
        st.metric("เปิดดูผลวิจัย", "พร้อม", border=True)
        st.metric("หลักฐานรวม", verdict[ai["verdict"]], border=True)
        st.metric("เดือนที่ AI ชี้ให้ตรวจ", f"{ai['flagged']} / {ai['scored']}", border=True)
        st.metric("E6 เลือกวิธีรายปี", {True: "ผ่าน", False: "ไม่ผ่าน", None: "ยังไม่ตรวจ"}[wf.get("passed")],
                  border=True)
    if ai["verdict"] == "blocked":
        st.warning("ดูผลย้อนหลังได้ แต่หลักฐานยังไม่พอรับรองกลยุทธ์ "
                   "ผลที่ผ่านเฉพาะข้อยังไม่ยืนยันความพร้อมสำหรับใช้เงินจริง")
    st.subheader("สิ่งที่ต้องตรวจและแก้")
    evidence = [
        ("coverage", "ราคาหุ้นใน Train", f"{tr['mean_priced_share']:.2%} จากขั้นต่ำ {status['coverage_min']:.0%}",
         "เพิ่มประวัติราคาหุ้นที่ขาด สัดส่วนนี้เป็นเพดานของ G5"),
        ("exits", "หุ้นที่ออกจากดัชนี", f"{ai['priced']}/{ai['exits']} จากเกณฑ์ {ai['exit_min']:.0%}",
         "ตรวจประวัติหุ้นที่ถูกถอด เปลี่ยนชื่อ หรือควบรวม"),
        ("regimes", "ตัวอย่างภาวะตลาด", f"Validation ขาลง {va['trends']['down']['months']}/{status['min_months']} เดือน",
         "ตรวจจำนวนเดือนและเหตุการณ์ทั้งสองช่วง ห้ามเติมเดือนซ้ำ"),
        ("G1", "กฎเลือกหุ้น", f"ผ่าน {sum(status['gates']['G1'].values())} จาก 2 สูตร", "ดูแท็บกฎเลือกหุ้นได้ผลไหม"),
        ("G3a", "ความต่างขาขึ้นและขาลง", "ตามเกณฑ์หลัก", "ตรวจขนาดตัวอย่างกับนัยสำคัญ"),
        ("G3b", "ปรับน้ำหนักตามตลาด", f"ผ่าน {sum(status['gates']['G3b'].values())} จาก 3 วิธี",
         "ตรวจผลทั้ง Train และ Validation"),
        ("E6", "เลือกวิธีรายปี", {"checked": "ตรวจซ้ำ 156 เดือน", "locked": "ยังไม่อนุมัติ",
                              "pending": "ยังไม่มีผลของคู่นี้"}[wf["state"]], "ดูรายละเอียดด้านล่าง"),
    ]
    st.dataframe(pd.DataFrame([{"รายการ": title, "ผล": "ผ่าน" if ai["checks"][k] else
                                "รอผล" if k == "E6" and wf["state"] != "checked" else "ยังไม่ผ่าน",
                                "หลักฐาน": fact, "วิธีตรวจต่อ": action}
                               for k, title, fact, action in evidence]), hide_index=True,
                 height="content", alt="หลักฐานและรายการติดตามแยกตามเกณฑ์")
    st.caption("สถานะรวมเป็นรายการตรวจเพิ่มเติม ไม่เปลี่ยนเกณฑ์วิจัยเดิม "
               "ตรวจความตรงของไฟล์ ผลรายเดือนและยอดพอร์ตรายวันแล้ว ไม่ได้รัน pytest ทุกครั้งที่เปิดหน้า")
    st.subheader("AI พบการเปลี่ยนแปลงอะไร")
    st.write("โมเดล k-NN ทำงานในเครื่อง เปรียบเทียบแต่ละเดือนกับ 5 เดือนที่คล้ายที่สุดในอดีต "
             "ดูการเปลี่ยนแปลงความครอบคลุมราคา จำนวนหุ้นที่จัดอันดับได้ และจำนวนหุ้นที่ราคาขาด "
             "เริ่มจากประวัติ 36 เดือน แล้วแจ้งเตือนเมื่อระยะห่างเกินเปอร์เซ็นไทล์ 99 ของอดีต")
    if ai["alerts"]:
        st.dataframe(pd.DataFrame([{
            "เดือนถือ": a["month"], "สิ่งที่ต่างมากที่สุด": a["driver"],
            "ค่าที่พบ": (f"{a['value']*100:+.2f} จุดเปอร์เซ็นต์" if a["feature"] == "coverage_change"
                        else f"{a['value']:+.0f} หุ้น" if a["feature"].endswith("change") else f"{a['value']:.0f} หุ้น"),
            "ระยะห่าง": round(a["score"], 3), "เกณฑ์เตือน": round(a["cutoff"], 3),
            "เดือนในอดีต": a["history"]} for a in ai["alerts"]]),
            hide_index=True, alt="เดือนที่การเปลี่ยนแปลงข้อมูลผิดจากรูปแบบก่อนหน้า")
    else:
        st.write("ไม่พบเดือนเกินเกณฑ์เตือนในชุดที่ประเมิน")
    st.caption("การแจ้งเตือนให้ตรวจซ้ำยังไม่ยืนยันว่าข้อมูลผิด และโมเดลอาจพลาดปัญหาที่เกิดซ้ำทุกเดือน "
               "กฎตรวจไฟล์และเกณฑ์วิจัยยังทำงานแยกกัน")
    if "volume" in ai["review"]:
        st.write(f"ตรวจรายการซื้อขายที่ปริมาณเป็นศูนย์ {status['volume']['zero_fills']} รายการ "
                 f"และปริมาณหาย {status['volume']['missing']} รายการ")
    if "hand_trace" in ai["review"]:
        st.write("ยังรอคนตรวจสูตร 3 หุ้นใน reports/hand_trace ก่อนยืนยันด้วยมือ")
    st.subheader("E6 · เลือกวิธีจัดพอร์ตจากอดีต")
    if wf["state"] != "checked":
        st.info("รออนุมัติกติกา E6" if wf["state"] == "locked" else "ยังไม่มีผล E6 ของรอบนี้")
        return
    st.write("ทุกสิ้นปีเลือกวิธีที่มี Sharpe สุทธิสูงสุดจากข้อมูลก่อนปีทดสอบ แล้ววัดกับพอร์ต 50/50 "
             "ตลอด 12 เดือนถัดไป เกณฑ์นี้ใช้ผลตอบแทนรายเดือนเดิม ไม่ได้จำลองต้นทุนเพิ่มตอนสลับวิธีข้ามปี")
    st.write(f"ผลต่างเฉลี่ย {wf['mean']*100:+.4f} จุดเปอร์เซ็นต์ต่อเดือน · p = {wf['p']:.4f} "
             f"(เกณฑ์ต่ำกว่า {wf['p_limit']:.2f}) · ครึ่งแรก {wf['halves'][0]*100:+.4f} "
             f"และครึ่งหลัง {wf['halves'][1]*100:+.4f} จุดเปอร์เซ็นต์ต่อเดือน")
    st.dataframe(pd.DataFrame([{"ปีทดสอบ": str(r["year"]), "เริ่มใช้ผล": r["start"], "ใช้ถึง": r["end"],
                                "เดือนที่ใช้เลือก": r["months"], "วิธีที่เลือก": PLAIN_METHOD[r["method"]],
                                "ผลต่างเฉลี่ยต่อเดือน (จุด %)": f"{100*r['diff']:+.4f}"} for r in wf["rows"]]),
                 height="content", hide_index=True, alt="วิธีจัดพอร์ตที่เลือกก่อนเริ่มปีทดสอบ 13 รอบ")
    st.caption("E6 เริ่มทดสอบปี 2006 ใช้ประวัติ 59 เดือนเพราะไม่มีผลเดือนมกราคม 2001 "
               "ส่วนหน้า Walk-Forward รอครบ 5 ปีเต็มจึงเริ่มปี 2007 และแสดงผลแต่ละวิธีแยกกัน "
               "ทั้งสองส่วนเป็นการประเมินย้อนหลัง ข้อมูล Holdout ยังอยู่นอกการตรวจนี้")
