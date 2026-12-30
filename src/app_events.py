"""Read-only viewer. Never import the separate event environment or open its research runs."""

import hashlib
import json
import re
from io import BytesIO

import pandas as pd
import streamlit as st

from src.manifest import sha256_file
from src.runs import latest_pair
from tools.event_replay import input_paths

NAMES = {
    "rotation": "ผู้นำลง แต่หุ้นส่วนใหญ่ขึ้น",
    "selloff": "ตลาดลงเป็นวงกว้าง",
    "spillover": "หุ้นที่เกี่ยวข้องเคลื่อนไหวมาก",
    "rebound": "ผู้นำเด้งกลับ",
    "narrow": "ดัชนีบวกแต่หุ้นบวกน้อย",
    "gap": "ราคาเปิดกระโดด",
    "unpriced": "ประเมินราคาไม่ได้",
    "overlap": "ข่าวหรือเหตุการณ์ซ้อน",
    "identity": "สมาชิกเปลี่ยน",
    "novel": "ประเภทข่าวที่ไม่เคยฝึก",
}


def checked(root, name, hashes):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError("File changed")
    return data


def load_events(repo):
    ev = repo / "event_rotation"
    root = ev / "artifacts/fixture"
    run = (root / "LATEST").read_text(encoding="utf8").strip()
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{7}", run):
        raise ValueError("Invalid fixture id")
    folder = root / run
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    code = sorted((ev / "src/rotation").glob("*.py")) + [ev / "uv.lock"]
    version = hashlib.sha256("".join(sha256_file(p) for p in code).encode()).hexdigest()
    if (
        manifest["run_id"] != run
        or manifest["mode"] != "fixture"
        or manifest["code_hash"] != version
        or manifest["research_status"] != "SIMULATED_ONLY"
        or manifest["software_status"] != "PIPELINE_PASSED"
    ):
        raise ValueError("Stale or wrong mode")
    hashes = manifest["artifacts"]
    review = json.loads(checked(folder, "event_review.json", hashes))
    days = pd.read_parquet(BytesIO(checked(folder, "event_days.parquet", hashes)))
    grid = checked(folder, "stress_grid_simulated.csv", hashes)
    frozen = json.loads(checked(folder, "config.json", hashes))
    if frozen.get("mode") != "fixture" or not frozen.get("fixture", {}).get("synthetic"):
        raise ValueError("Unexpected configuration")
    if (
        review["mode"] != "fixture"
        or review["monitor"]["sessions"] != len(days)
        or not days["mode"].eq("fixture").all()
    ):
        raise ValueError("Mixed results")
    return review, days, grid, run


def load_replay(paths):
    root = paths.reports / "event_replay"
    summary = json.loads(
        checked(root, "replay.json", {"replay.json": (root / "replay.sha256").read_text().strip()})
    )
    tr, va = latest_pair(paths)
    if summary["inputs"] != [sha256_file(f) for f in input_paths(paths, tr, va)]:
        raise ValueError("New inputs")
    return (
        summary,
        checked(root, "continuous.csv", summary["files"]),
        checked(root, "missing_exits.csv", summary["files"]),
    )


def show_events(paths):
    st.header("ถ้าหุ้นผู้นำร่วง ระบบรู้ตัวทันไหม")
    st.caption("ตรวจพอร์ตต่อเนื่องจากข้อมูลพัฒนาเดิม และทดสอบการรับมือเหตุการณ์ด้วยตลาดจำลองแยกกัน")
    st.subheader("1  •  ผลย้อนหลังจริงของวิธีที่ E6 เคยเลือก")
    try:
        summary, continuous, lost = load_replay(paths)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError):
        st.warning("ยังตรวจสอบผลพอร์ตต่อเนื่องไม่ได้ ให้รัน CHECK_EVENTS.bat เพื่อสร้างผลจากคู่ข้อมูลปัจจุบัน")
    else:
        with st.container(horizontal=True):
            st.metric("ระยะทดสอบ", f"{summary['months']} เดือน", border=True)
            st.metric("เหนือ 50/50 เฉลี่ยต่อเดือน", f"{summary['mean_delta'] * 100:+.4f} จุด %", border=True)
            st.metric(
                "ขาดราคาก่อนออกจากดัชนี", f"{sum(summary['reasons'].values())} / {summary['exits']}", border=True
            )
        st.caption(
            "ปี 2006–2018 • ใช้น้ำหนักเดิม พกเงินสดและหุ้นข้ามปี หักต้นทุนและลองซื้ออีกครั้งเมื่อขายได้ ผลนี้เป็นการตรวจเพิ่มเติม แยกจากคะแนน E6 ที่บันทึกไว้"
        )
        if summary["volume_flags"] or summary["stale_marks"]:
            st.warning(
                f"ต้องตรวจรายการซื้อขาย {len(summary['volume_flags'])} รายการที่ปริมาณเป็นศูนย์หรือหายไป และพบการใช้ราคาค้างรวม {summary['stale_marks']} หุ้น-วัน"
            )
            if summary["volume_flags"]:
                st.dataframe(
                    pd.DataFrame(summary["volume_flags"]),
                    hide_index=True,
                    alt="รายการที่ต้องตรวจราคาเปิดจากแหล่งอื่น",
                )
        try:
            daily_bytes = checked(paths.reports / "event_replay", "leader_days.csv", summary["files"])
            daily = pd.read_csv(BytesIO(daily_bytes))
            observed = daily.status.isin(["rotation", "other"])
            rows = daily[daily.status == "rotation"]
            st.markdown("**หุ้นที่ถือมากที่สุดลงสวนกับหุ้นอื่นกี่วัน**")
            st.markdown(
                f"พบ **{len(rows):,} วัน** จาก {observed.sum():,} วันที่วัดได้ · วัดไม่ได้ {(~observed).sum():,} วัน"
            )
            st.caption(
                "ใช้หุ้นที่มีมูลค่าสูงสุดในพอร์ตเมื่อปิดวันก่อน หากลงอย่างน้อย 2% และหุ้นอื่นที่ถือเกินครึ่งขึ้น ให้นับเป็นวันที่ราคาสวนทางกัน เกณฑ์นี้ใช้สำรวจย้อนหลังเท่านั้น ไม่ได้ใช้เลือกหุ้น"
            )
            table = (
                rows.groupby(["quarter", "trend"])
                .size()
                .reindex(
                    pd.MultiIndex.from_product([[1, 2, 3, 4], ["up", "down"]], names=["quarter", "trend"]),
                    fill_value=0,
                )
            )
            denom = daily[observed].groupby(["quarter", "trend"]).size().reindex(table.index, fill_value=0)
            cells = (table.astype(str) + " / " + denom.astype(str)).where(denom > 0, "ข้อมูลไม่พอ").unstack()
            st.dataframe(
                cells.rename(columns={"up": "ขาขึ้น", "down": "ขาลง"}).rename_axis("ไตรมาส"),
                alt="วันเกิดเหตุเทียบกับวันที่วัดได้ตามภาวะตลาดเมื่อเลือกพอร์ต",
            )
            st.caption(
                "แต่ละช่องแสดงวันที่เกิดเหตุ / วันที่วัดได้ รวมทั้งช่วงพัฒนาและยืนยัน ใช้ทิศทางตลาดที่ทราบ ณ รอบเลือกพอร์ตรายเดือน วันติดกันอาจเป็นเหตุเดียวกัน"
            )
            if len(rows):
                st.dataframe(
                    rows[
                        [
                            "date",
                            "leader",
                            "weight",
                            "leader_return",
                            "peer_breadth",
                            "portfolio_net",
                            "next_open_to_open",
                        ]
                    ].rename(
                        columns={
                            "date": "วัน",
                            "leader": "หุ้น",
                            "weight": "น้ำหนักเดิม",
                            "leader_return": "หุ้นหลัก",
                            "peer_breadth": "หุ้นอื่นที่ขึ้น",
                            "portfolio_net": "ทั้งพอร์ต",
                            "next_open_to_open": "หุ้นหลักหลังเปิดวันถัดไป",
                        }
                    ),
                    hide_index=True,
                    column_config={
                        k: st.column_config.NumberColumn(format="percent")
                        for k in ["น้ำหนักเดิม", "หุ้นหลัก", "หุ้นอื่นที่ขึ้น", "ทั้งพอร์ต", "หุ้นหลักหลังเปิดวันถัดไป"]
                    },
                    alt="วันหุ้นหลักสวนทางพร้อมผลวันถัดไป",
                )
                st.caption(
                    "คอลัมน์สุดท้ายวัดหุ้นตัวเดิมจากราคาเปิดวันถัดไปถึงราคาเปิดอีกวัน เป็นข้อมูลภายหลัง ไม่ได้สมมติว่าหลบการขาดทุนก่อนหน้านั้นได้"
                )
            st.download_button("โหลดผลตรวจราคาจริงทุกวัน", daily_bytes, "leader_days.csv", "text/csv")
        except (ValueError, OSError, KeyError):
            st.error("ต้องตรวจสอบไฟล์ราคาผู้นำรายวันใหม่")
        st.download_button("โหลดผลพอร์ตทั้งสองรายเดือน", continuous, "continuous.csv", "text/csv")
        st.download_button("โหลดรายชื่อหุ้นที่ขาดพร้อมสาเหตุ", lost, "missing_exits.csv", "text/csv")
    st.subheader("2  •  เมื่อตลาดเปลี่ยนแต่ไม่มีข่าว")
    st.warning("ส่วนนี้และตารางถัดไปใช้ตลาดจำลองเท่านั้น ยังไม่มีทะเบียนเหตุการณ์จริงอิสระสำหรับวัดการเตือนผิด")
    try:
        review, days, grid, run = load_events(paths.repo)
    except (ValueError, OSError, KeyError, TypeError):
        st.error("ผลจำลองไม่ครบหรือไม่ตรงกับโค้ดปัจจุบัน ให้รัน CHECK_EVENTS.bat")
        return
    monitor = review["monitor"]
    st.caption(f"รอบจำลอง {run} · ผู้นำในแบบตรวจคือหุ้นที่ผลตอบแทน 20 วันสูงสุด ณ วันก่อนหน้า ราคาสวนทางกันไม่ยืนยันการย้ายเงิน")
    with st.container(horizontal=True):
        st.metric("วันซื้อขายทั้งหมด", monitor["sessions"], border=True)
        st.metric("ราคาผิดสังเกตแต่ไม่มีข่าวใหม่", monitor["price_silent"], border=True)
        st.metric(
            "รับทัน / ช้า / พลาด ตามทะเบียนจำลอง",
            f"{monitor['on_time']} / {monitor['late']} / {monitor['missed']}",
            border=True,
        )
    st.caption(
        "การรับข่าวนับที่รอบตัดสินใจแรกหลังเผยแพร่ จำนวนวันที่ราคาผิดสังเกตเป็นรายการให้ตรวจเพิ่ม ไม่ใช่จำนวนข่าวที่พลาดแน่นอน"
    )
    scenario = st.selectbox(
        "สำรวจเหตุการณ์จำลอง",
        ["silent", "all", *NAMES],
        format_func=lambda k: {"all": "ทุกวัน", "silent": "วันที่ราคาผิดสังเกตแต่ไม่มีข่าวใหม่", **NAMES}[k],
    )
    visible = (
        days
        if scenario == "all"
        else days[days.price_silent]
        if scenario == "silent"
        else days[days.scenarios.str.split("|").apply(lambda tags: scenario in tags)]
    )
    if visible.empty:
        st.info("ไม่มีตัวอย่างประเภทนี้ในรอบจำลอง จึงยังสรุปไม่ได้")
    else:
        short = visible[["date", "leader", "leader_return", "breadth", "alerts", "scenarios"]].copy()
        short["scenarios"] = short.scenarios.map(
            lambda tags: " · ".join(NAMES[k] for k in tags.split("|") if k)
        )
        short.columns = ["วันที่", "ผู้นำ", "ผลตอบแทนผู้นำ", "สัดส่วนหุ้นอื่นที่ขึ้น", "ข่าวใหม่", "สิ่งที่พบ"]
        st.dataframe(
            short,
            hide_index=True,
            alt="ผลการตรวจรายวันตามประเภทที่เลือก",
            column_config={
                k: st.column_config.NumberColumn(format="percent") for k in ("ผลตอบแทนผู้นำ", "สัดส่วนหุ้นอื่นที่ขึ้น")
            },
        )
    st.download_button(
        "โหลดทะเบียนจำลองทุกวัน", days.to_csv(index=False).encode("utf-8-sig"), "event_days.csv", "text/csv"
    )
    st.markdown("**จำนวนวันตามไตรมาสและทิศทางตลาดจำลอง**")
    cells = pd.DataFrame(monitor["cells"]).pivot(index="quarter", columns="regime", values="days")
    st.dataframe(
        cells.rename(columns={"up": "ขึ้น", "down": "ลง", "flat_or_missing": "ทรงตัวหรือขาดข้อมูล"}).rename_axis(
            "ไตรมาส"
        ),
        alt="จำนวนวันแยกตามไตรมาสและทิศทาง 20 วันก่อนหน้า",
    )
    st.caption("ใช้ทิศทางผลตอบแทนตลาด 20 วันถึงวันก่อนหน้าในตลาดจำลอง เกณฑ์นี้แยกจากภาวะตลาดรายเดือนของ Factor Lab")
    st.subheader("3  •  รู้ว่าไม่เคยเห็น หรือแค่ไม่ตอบ")
    types = {"familiar": "คุ้นเคย", "shifted": "กลุ่มเดิมแต่ผันผวนสูง", "new_type": "กลุ่มใหม่"}
    policies = {
        "original": "กฎเดิม",
        "gate_off": "ปิดกฎบังคับงดจากชื่อกลุ่ม",
        "no_family": "ฝึกใหม่โดยตัดชื่อกลุ่มและข้อความ",
    }
    table = []
    for name, values in review["diagnostic"]["by_type"].items():
        for key, v in values.items():
            table.append(
                {
                    "รุ่น": policies[name],
                    "เคส": types[key],
                    "เหตุการณ์": v["events"],
                    "สัดส่วนที่ตอบ": v["coverage"],
                    "ความคลาดเคลื่อน": v["brier"],
                    "แถวที่เสนอ": v["candidates"],
                }
            )
    st.dataframe(
        pd.DataFrame(table),
        hide_index=True,
        alt="ความครอบคลุมและความคลาดเคลื่อนของสามรุ่น",
        column_config={"สัดส่วนที่ตอบ": st.column_config.NumberColumn(format="percent")},
    )
    st.caption(
        "นับรอบแรกต่อเหตุการณ์ เฉลี่ยสัดส่วนหุ้นที่ตอบรวมกรณีรอ ค่าคลาดเคลื่อน Brier ต่ำดีกว่า ช่องว่างหมายถึงวัดไม่ได้ ห้ามเทียบค่าต่างรุ่นโดยไม่ดูสัดส่วนที่ตอบ"
    )
    with st.expander("ดูผลซ่อนประเภทข่าวก่อนฝึกและทดสอบซ้ำ"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "วันถือ": h,
                        "กลุ่มที่กันออก": fam,
                        "เหตุการณ์": v["heldout_clusters"],
                        "คำตัดสิน": v["decisions"],
                        "งด": v["counts"].get("Abstain", 0),
                        "รอ": v["counts"].get("Wait", 0),
                        "เสนอ": v["counts"].get("Candidate", 0),
                    }
                    for h, groups in review["stress"].items()
                    for fam, v in groups.items()
                ]
            ),
            hide_index=True,
            alt="จำนวนคำตัดสินที่วัดได้หลังนำกลุ่มข่าวออกก่อนฝึก",
        )
        st.caption("งดทุกครั้งอาจเกิดจากกฎที่ตรวจชื่อกลุ่ม จึงยังใช้ยืนยันความสามารถรับมือรูปแบบใหม่ไม่ได้")
    st.markdown("**หลังหักต้นทุนแล้ว ชนะทางเลือกง่าย ๆ หรือไม่**")
    paired = review["diagnostic"]["paired"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "เปรียบเทียบกับ": label,
                    "กลุ่มอิสระ": paired[k]["blocks"],
                    "ส่วนต่างเฉลี่ย": paired[k]["mean"],
                    "ขอบล่าง": paired[k]["lower"],
                    "ขอบบน": paired[k]["upper"],
                }
                for k, label in [("cash", "ถือเงินสด"), ("always_rank", "จัดอันดับทุกครั้ง")]
            ]
        ),
        column_config={
            k: st.column_config.NumberColumn(format="percent") for k in ["ส่วนต่างเฉลี่ย", "ขอบล่าง", "ขอบบน"]
        },
        hide_index=True,
        alt="ส่วนต่างสุทธิต่อรอบจำลองและช่วงประมาณค่าที่ปรับสำหรับสองคู่",
    )
    st.caption(
        "ทดสอบรอบละหนึ่งวัน รวมรอบที่งดตัดสินใจ จัดข่าวซ้อนให้อยู่กลุ่มเดียวกัน ช่วงประมาณค่าปรับสำหรับสองคู่ ผลจำลองไม่รับรองผลตอบแทนจริง"
    )
    st.subheader("4  •  ความเสียหายก่อนปรับและหลังปรับ")
    st.caption(
        "ตัวอย่างสมมติ ถือหุ้นหลัก 10% ส่วนที่เหลือขึ้น 1% หุ้นหลักร่วง 15% ก่อนรู้ตอนปิดตลาด พอร์ตเสียไปแล้ว 0.60% ก่อนปรับได้จริง เปรียบเทียบถือกับขายส่วนนี้เป็นเงินสดในเช้าวันถัดไป"
    )
    st.download_button(
        "โหลดผลจำลอง 144 กรณี รวมขายไม่ได้และเด้งกลับ", grid, "stress_grid_simulated.csv", "text/csv"
    )
    st.info("ใช้ตรวจแบบจำลองได้ หลักฐานตลาดจริงยังไม่พอ ดูเงื่อนไขที่ยังขาดในหน้า [AI](?view=AI)")
