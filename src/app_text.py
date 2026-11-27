"""Thai explanations for the app: column labels and help, glossary, verdict sentences, data-source table.

No numbers are invented here: every number in a verdict sentence is read from metrics.json (its path is
returned with the sentence so tests can check it), and thresholds come from the config.
"""

from __future__ import annotations

import math
import re

# ----------------------------------------------------------------------------- formatting
KINDS = ("pct", "num2", "num3", "int", "bps", "text", "bool")


def fmt_value(kind: str, v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    if kind == "pct":
        return f"{v * 100:.2f}%"
    if kind == "num2":
        return f"{v:.2f}"
    if kind == "num3":
        return f"{v:.3f}"
    if kind == "int":
        return f"{int(round(v))}"
    if kind == "bps":
        return f"{v:.1f} bps"
    return str(v)


# ----------------------------------------------------------------------------- methods
METHOD_DESC = {
    "static": "ผสม Momentum กับ Low Vol ครึ่งต่อครึ่งตลอดเวลา (ตัวตั้งต้น)",
    "market_only": "ลดน้ำหนัก Momentum เมื่อตลาดเป็นขาลงหรือผันผวนสูง",
    "factor_only": "เพิ่มน้ำหนักให้สัญญาณที่ทำผลงานดีกว่าในช่วง 63 วันล่าสุด (RS63)",
    "both": "ค่าเฉลี่ยของ market_only กับ factor_only",
    "static_matched_market_only": "น้ำหนักคงที่เท่าค่าเฉลี่ยของ market_only — ตัวเทียบ ลงทุนจริงไม่ได้",
    "static_matched_factor_only": "น้ำหนักคงที่เท่าค่าเฉลี่ยของ factor_only — ตัวเทียบ ลงทุนจริงไม่ได้",
    "static_matched_both": "น้ำหนักคงที่เท่าค่าเฉลี่ยของ both — ตัวเทียบ ลงทุนจริงไม่ได้",
}

STATE_DESC = {
    "up_calm": "ขาขึ้น · สงบ", "up_stress": "ขาขึ้น · ผันผวนสูง", "down_calm": "ขาลง · สงบ",
    "down_stress": "ขาลง · ผันผวนสูง", "up": "ขาขึ้น (รวม)", "down": "ขาลง (รวม)", "undefined": "ข้อมูลยังไม่พอ",
}

MISSING_REASONS = {
    "no_yahoo_data": "Yahoo ไม่มีข้อมูลชื่อย่อนี้ (มักเป็นหุ้นที่ถูกถอดหรือควบรวมไปแล้ว)",
    "ticker_reuse": "ชื่อย่อนี้ถูกนำไปใช้ใหม่ ข้อมูลที่มีเป็นของบริษัทอื่น จึงไม่ใช้",
    "override_excluded": "คุณสั่งตัดออกใน data/overrides.csv",
    "gap": "ราคาขาดช่วงชั่วคราว",
    "terminated": "ราคาหยุดถาวร (ถูกถอดหรือควบรวม)",
    "pending": "ราคาหยุดใกล้วันสุดท้ายของข้อมูล ยังไม่รู้ว่าถาวรหรือไม่",
    "late_history": "ข้อมูลราคาเริ่มช้ากว่าวันที่เข้าดัชนีเล็กน้อย",
}

# ----------------------------------------------------------------------------- columns
_P = "ต่อเดือน"
COLUMN_SPECS: dict[str, tuple[str, str, str]] = {
    # index / text columns
    "factor": ("สัญญาณ", "text", "Momentum = หุ้นที่ราคาขึ้นแรงช่วง 12 เดือนก่อน (ไม่นับเดือนล่าสุด); "
               "Low Vol = หุ้นที่ราคาแกว่งน้อยใน 63 วันทำการล่าสุด"),
    "factor · state": ("สัญญาณ · สภาพตลาด", "text", "ขาขึ้น/ขาลง = ดัชนี S&P 500 อยู่เหนือ/ใต้ค่าเฉลี่ย 200 วัน; "
                       "สงบ/ผันผวนสูง = ความผันผวน 21 วันต่ำกว่า/สูงกว่า percentile 80 ของ 3 ปีก่อนหน้า"),
    "statistic": ("สิ่งที่วัด", "text", "สถิติที่ใช้ทดสอบคำถามหลักของงานวิจัย (ประกาศไว้ล่วงหน้าใน prereg.md)"),
    "method": ("วิธีผสม", "text", "วิธีกำหนดสัดส่วนเงินระหว่างกลุ่ม Momentum กับกลุ่ม Low Vol"),
    "description": ("วิธีนี้คืออะไร", "text", "คำอธิบายสั้น ๆ ของวิธีผสม"),
    "type": ("ประเภท", "text", "ลงทุนได้จริง หรือ ตัวเทียบที่ใช้ค่าเฉลี่ยทั้งช่วง (ต้องรู้อนาคต) จึงลงทุนจริงไม่ได้"),
    "comparison": ("การเปรียบเทียบ", "text", "วิธีปรับน้ำหนักตามสภาพตลาด เทียบกับวิธีน้ำหนักคงที่"),
    "quarter": ("ไตรมาส", "text", "ไตรมาสตามปฏิทิน"),
    "benchmark": ("ตัวเทียบ", "text", "EW = ถือหุ้นทุกตัวที่ใช้ได้เท่ากัน; SPY = กองทุนดัชนี S&P 500 รวมปันผล"),
    "diagnostic": ("ตัวชี้วัดเสริม", "text", "ใช้ประกอบความเข้าใจเท่านั้น ไม่ใช้ตัดสิน Gate"),
    "run": ("run", "text", "parent = run เดิม; variant = run ที่ Agent เปลี่ยนกฎ 1 ข้อ"),
    "flag": ("หมายเหตุ", "text", "ข้อมูลไม่พอ = น้อยกว่า 24 เดือน หรือน้อยกว่า 3 ช่วง จึงยังสรุปไม่ได้"),
    # ranking metrics
    "mean IC": ("IC เฉลี่ย", "num3", "สหสัมพันธ์แบบอันดับ (Spearman) ระหว่างคะแนนสิ้นเดือนกับผลตอบแทนเดือนถัดไป เฉลี่ยทุกเดือน; "
                "มากกว่า 0 = หุ้นคะแนนสูงมักได้ผลตอบแทนดีกว่า; 0.02–0.05 ถือว่ามีประโยชน์ในงานจริง"),
    "NW t": ("ค่า t", "num2", "ความเชื่อมั่นทางสถิติของค่าเฉลี่ย ปรับผลที่เดือนติดกันมักคล้ายกัน (Newey–West); "
             "ประมาณ 2 ขึ้นไปแปลว่าไม่น่าเกิดจากโชค (เกณฑ์ G1)"),
    "ICIR": ("ICIR", "num2", "IC เฉลี่ยหารความแกว่งของ IC คูณ √12 = สัญญาณสม่ำเสมอแค่ไหนต่อปี ยิ่งสูงยิ่งสม่ำเสมอ"),
    "months": ("จำนวนเดือน", "int", "จำนวนเดือนที่ใช้คำนวณ"),
    "Q5-Q1": ("Q5 − Q1", "pct", f"ผลตอบแทน{_P}ของกลุ่มคะแนนสูงสุดลบกลุ่มต่ำสุด = สัญญาณแยกหุ้นดีกับหุ้นแย่ได้แค่ไหน; บวก = ใช้ได้"),
    "Q5-Q1 NW t": ("ค่า t ของ Q5 − Q1", "num2", "ความเชื่อมั่นทางสถิติของ Q5 − Q1; 2 ขึ้นไปผ่านเกณฑ์ G1"),
    "Q5-EW": ("Q5 − ตลาดเฉลี่ย", "pct", f"ผลตอบแทน{_P}ที่กลุ่มคะแนนสูงสุดชนะการถือหุ้นทุกตัวเท่ากัน (EW)"),
    "Q5-EW NW t": ("ค่า t ของ Q5 − ตลาดเฉลี่ย", "num2", "ความเชื่อมั่นทางสถิติของ Q5 − ตลาดเฉลี่ย"),
    "mean Q5-Q1": ("Q5 − Q1 เฉลี่ย", "pct", f"ผลตอบแทน{_P}ของกลุ่มบนลบกลุ่มล่าง เฉพาะเดือนที่ตลาดอยู่ในสภาพนั้น"),
    "t": ("ค่า t", "num2", "ความเชื่อมั่นทางสถิติ (Newey–West); ประมาณ 2 ขึ้นไปถือว่าเชื่อได้"),
    "episodes": ("จำนวนช่วง", "int", "ช่วง = เดือนติดกันที่ตลาดอยู่ในสภาพเดียวกัน; ต้องมีอย่างน้อย 3 ช่วงจึงไม่ใช่เหตุการณ์ครั้งเดียว"),
    "Up mean": ("เฉลี่ยตอนขาขึ้น", "pct", f"Momentum Q5 − Q1 {_P} ในเดือนที่ตลาดเป็นขาขึ้น"),
    "Down mean": ("เฉลี่ยตอนขาลง", "pct", f"Momentum Q5 − Q1 {_P} ในเดือนที่ตลาดเป็นขาลง"),
    "difference": ("ส่วนต่าง", "pct", "ค่าซ้ายลบค่าขวาในแถวเดียวกัน (ขาขึ้น − ขาลง หรือ both − factor_only)"),
    "p (one-sided)": ("p-value", "num3", "โอกาสที่จะเห็นผลอย่างน้อยเท่านี้ถ้าความจริงไม่มีผลอะไรเลย (คำนวณด้วย block bootstrap); "
                      "ยิ่งต่ำยิ่งเชื่อได้ เกณฑ์ 0.05 สำหรับ G3a และ 0.10 สำหรับ G3b/G4"),
    "Up months": ("เดือนขาขึ้น", "int", "จำนวนเดือนที่ตลาดเป็นขาขึ้น"),
    "Down months": ("เดือนขาลง", "int", "จำนวนเดือนที่ตลาดเป็นขาลง; ต้องมีอย่างน้อย 24 เดือน"),
    "Up episodes": ("ช่วงขาขึ้น", "int", "จำนวนช่วงขาขึ้นที่แยกจากกัน"),
    "Down episodes": ("ช่วงขาลง", "int", "จำนวนช่วงขาลงที่แยกจากกัน; ต้องมีอย่างน้อย 3 ช่วง"),
    # performance
    "net Sharpe (ann.)": ("Sharpe สุทธิต่อปี", "num2", "ผลตอบแทนที่เกินดอกเบี้ยพันธบัตร 3 เดือน หารความผันผวน คิดต่อปี "
                          "หลังหักต้นทุนซื้อขาย 7 bps; ราว 0.5 = พอใช้ ราว 1 = ดี"),
    "gross Sharpe (ann.)": ("Sharpe ก่อนหักต้นทุน", "num2", "เหมือน Sharpe สุทธิแต่ไม่หักต้นทุนซื้อขาย"),
    "net CAGR": ("ผลตอบแทนทบต้นต่อปี (สุทธิ)", "pct", "ผลตอบแทนเฉลี่ยแบบทบต้นต่อปีหลังหักต้นทุน"),
    "gross CAGR": ("ผลตอบแทนทบต้นต่อปี (ก่อนต้นทุน)", "pct", "ผลตอบแทนเฉลี่ยแบบทบต้นต่อปีก่อนหักต้นทุน"),
    "vol": ("ความผันผวนต่อปี", "pct", "ส่วนเบี่ยงเบนมาตรฐานของผลตอบแทนรายเดือน คิดเป็นต่อปี"),
    "max drawdown": ("ลดลงหนักสุด", "pct", "พอร์ตเคยลดลงจากจุดสูงสุดเดิมมากที่สุดเท่าไร (ติดลบ ยิ่งใกล้ 0 ยิ่งดี)"),
    "turnover / rebalance": ("การซื้อขายต่อเดือน", "pct", "สัดส่วนของพอร์ตที่ต้องซื้อขายในการปรับพอร์ตแต่ละเดือน"),
    "cost drag / yr": ("ต้นทุนที่เสียต่อปี", "pct", "ผลตอบแทนที่หายไปต่อปีเพราะต้นทุนซื้อขาย"),
    "break-even bps": ("ต้นทุนคุ้มทุน", "bps", "ต้นทุนต่อข้าง (bps) ที่ทำให้ Sharpe สุทธิลดลงเท่ากับการถือหุ้นทุกตัวเท่ากันก่อนหักต้นทุน; "
                       "0 = แพ้ตัวเทียบแม้ไม่มีต้นทุนเลย; 1 bps = 0.01%"),
    "avg w_MOM": ("น้ำหนัก Momentum เฉลี่ย", "pct", "สัดส่วนเงินในกลุ่ม Momentum โดยเฉลี่ย (ส่วนที่เหลืออยู่ในกลุ่ม Low Vol)"),
    "DSR": ("DSR", "num3", "Deflated Sharpe Ratio: ความน่าจะเป็นที่ Sharpe จริงมากกว่าศูนย์ หลังคิดว่าเราลองมาแล้วกี่แบบ "
            "(ยิ่งลองมาก ยิ่งต้องเข้มขึ้น); เกณฑ์ 0.95"),
    "pending held at end": ("หุ้นราคาค้างตอนจบ", "int", "หุ้นที่ถืออยู่ตอนจบช่วงซึ่งราคาหยุดไม่ถึง 10 วันก่อนจบข้อมูล "
                            "(ยังไม่รู้ว่าถูกถอดหรือแค่ข้อมูลขาด) คิดมูลค่าที่ราคาสุดท้าย"),
    "Sharpe_m stress haircut": ("Sharpe รายเดือน (สถานการณ์แย่)", "num3", "สมมติว่าหุ้นที่ถูกถอดขายได้ต่ำกว่าราคาสุดท้าย 30%"),
    "Sharpe_m difference": ("ส่วนต่าง Sharpe รายเดือน", "num3", "Sharpe ของวิธีปรับน้ำหนัก ลบ Sharpe ของวิธีเทียบ; บวก = ดีกว่า"),
    "90% CI low": ("ช่วงเชื่อมั่น 90% ล่าง", "num3", "ขอบล่างของช่วงที่ค่าจริงน่าจะอยู่ (90%) จาก bootstrap"),
    "90% CI high": ("ช่วงเชื่อมั่น 90% บน", "num3", "ขอบบนของช่วงที่ค่าจริงน่าจะอยู่ (90%) จาก bootstrap; ถ้าคร่อม 0 แปลว่ายังสรุปไม่ได้"),
    "Sharpe (ann.)": ("Sharpe ต่อปี", "num2", "ผลตอบแทนที่เกินดอกเบี้ยหารความผันผวน คิดต่อปี"),
    "CAGR": ("ผลตอบแทนทบต้นต่อปี", "pct", "ผลตอบแทนเฉลี่ยแบบทบต้นต่อปี"),
    "value": ("ค่า", "num3", "สหสัมพันธ์ของ Momentum Q5 − Q1 ของเรากับปัจจัย Momentum ของ Ken French "
              "(คนละวิธีสร้าง จึงไม่ต้องสูง ใช้ประกอบเท่านั้น)"),
    # members / trace columns
    "id": ("หุ้น", "text", "ชื่อย่อแบบ Yahoo (จุดเปลี่ยนเป็นขีด เช่น BRK.B → BRK-B)"),
    "raw_ticker": ("ชื่อย่อในรายชื่อ S&P", "text", "ชื่อย่อตามไฟล์รายชื่อสมาชิกดัชนี ณ วันนั้น"),
    "priced": ("มีราคาที่ T", "bool", "มีราคาปิดในวันสิ้นเดือน T หรือไม่"),
    "missing_reason": ("เหตุที่ไม่มีราคา", "text", "; ".join(f"{k} = {v}" for k, v in MISSING_REASONS.items())),
    "mom": ("Momentum (ค่าดิบ)", "num3", "ราคา 21 วันทำการก่อน T หารราคา 252 วันก่อน T ลบ 1 (ผลตอบแทน 12 เดือนไม่นับเดือนล่าสุด)"),
    "lv": ("Low Vol (ค่าดิบ)", "num3", "ลบของส่วนเบี่ยงเบนมาตรฐานของผลตอบแทนรายวัน 63 วันล่าสุด (ยิ่งใกล้ 0 ยิ่งนิ่ง)"),
    "mom_n": ("วันที่มีข้อมูล (252 วัน)", "int", "จำนวนผลตอบแทนรายวันที่ใช้ได้ใน 252 วัน; ต้องอย่างน้อย 220 วัน"),
    "lv_n": ("วันที่มีข้อมูล (63 วัน)", "int", "จำนวนผลตอบแทนรายวันที่ใช้ได้ใน 63 วัน; ต้องอย่างน้อย 55 วัน"),
    "mom_eligible": ("ใช้ได้กับ Momentum", "bool", "มีราคาที่ T และข้อมูลพอคำนวณ Momentum"),
    "lv_eligible": ("ใช้ได้กับ Low Vol", "bool", "มีราคาที่ T และข้อมูลพอคำนวณ Low Vol"),
    "eligible": ("ใช้ได้อย่างน้อย 1 สัญญาณ", "bool", "นับเป็นสมาชิกของตัวเทียบ EW"),
    "mom_pct": ("อันดับ Momentum (percentile)", "num2", "0–100 เทียบกับหุ้นที่ใช้ได้ทั้งหมดในเดือนนั้น; 100 = แรงที่สุด"),
    "lv_pct": ("อันดับ Low Vol (percentile)", "num2", "0–100; 100 = นิ่งที่สุด"),
    "mom_q": ("กลุ่ม Momentum (1–5)", "int", "แบ่งหุ้นเป็น 5 กลุ่มตามอันดับ กลุ่มละ 20%; 5 = ดีที่สุด"),
    "lv_q": ("กลุ่ม Low Vol (1–5)", "int", "5 = นิ่งที่สุด"),
    "in_mom_sleeve": ("อยู่ในพอร์ต Momentum", "bool", "อยู่ในกลุ่ม Q5 ของ Momentum จึงถูกซื้อในพอร์ต Momentum"),
    "in_lv_sleeve": ("อยู่ในพอร์ต Low Vol", "bool", "อยู่ในกลุ่ม Q5 ของ Low Vol จึงถูกซื้อในพอร์ต Low Vol"),
    "hold_mom": ("ถือจริงใน Momentum", "bool", "ปกติเท่ากับคอลัมน์ก่อนหน้า ต่างเฉพาะการทดลองของ Agent ที่ใช้กฎ hold buffer"),
    "hold_lv": ("ถือจริงใน Low Vol", "bool", "ปกติเท่ากับคอลัมน์ก่อนหน้า ต่างเฉพาะการทดลองของ Agent ที่ใช้กฎ hold buffer"),
}

COLUMN_SPECS.update({
    "date": ("วันที่ (T)", "text", "วันทำการสุดท้ายของเดือนที่ใช้ตัดสินใจ"),
    "active63_mom": ("Momentum เกินตลาด 63 วัน", "pct", "ผลตอบแทน 63 วันของพอร์ต Momentum ลบของตัวเทียบ EW"),
    "active63_lv": ("Low Vol เกินตลาด 63 วัน", "pct", "ผลตอบแทน 63 วันของพอร์ต Low Vol ลบของตัวเทียบ EW"),
    "rs63": ("RS63", "pct", "Momentum เกินตลาด ลบ Low Vol เกินตลาด; บวก = Momentum แรงกว่า (วิธี factor_only ให้น้ำหนัก Momentum มากขึ้น)"),
    "activedd21_mom": ("ความเสียหายช่วงแพ้ตลาด Momentum", "pct", "ActiveDD21: ขนาดการแพ้ตลาดใน 21 วันล่าสุด คิดต่อปี (ใช้อธิบายเท่านั้น)"),
    "activedd21_lv": ("ความเสียหายช่วงแพ้ตลาด Low Vol", "pct", "ActiveDD21 ของพอร์ต Low Vol (ใช้อธิบายเท่านั้น)"),
    "activedd21_mom_pct": ("ActiveDD21 Momentum (percentile)", "num2", "เทียบกับประวัติของพอร์ตเอง 0–100; สูง = แพ้ตลาดหนักกว่าปกติ"),
    "activedd21_lv_pct": ("ActiveDD21 Low Vol (percentile)", "num2", "เทียบกับประวัติของพอร์ตเอง 0–100"),
})

for _i in range(1, 6):
    COLUMN_SPECS[f"Q{_i}"] = (f"Q{_i}" + (" (ต่ำสุด)" if _i == 1 else " (สูงสุด)" if _i == 5 else ""), "pct",
                              f"ผลตอบแทนเฉลี่ย{_P}ของหุ้นกลุ่มที่ {_i} (แบ่ง 5 กลุ่มตามคะแนน กลุ่มละ 20%) ถือแบบน้ำหนักเท่ากัน")

MEMBER_COLUMNS = ["id", "raw_ticker", "priced", "missing_reason", "mom", "lv", "mom_n", "lv_n", "mom_eligible",
                  "lv_eligible", "mom_pct", "lv_pct", "mom_q", "lv_q", "in_mom_sleeve", "in_lv_sleeve", "hold_mom",
                  "hold_lv", "eligible"]


def column_spec(name: str) -> tuple[str, str, str]:
    if name in COLUMN_SPECS:
        return COLUMN_SPECS[name]
    m = re.fullmatch(r"Sharpe_m @(\d+(?:\.\d+)?) bps", name)
    if m:
        return (f"Sharpe รายเดือน @ {m.group(1)} bps", "num3",
                f"Sharpe รายเดือนหลังหักต้นทุน {m.group(1)} bps ต่อข้าง (ทดสอบว่าถ้าต้นทุนแพงขึ้นยังรอดไหม)")
    m = re.fullmatch(r"CAGR @(\d+(?:\.\d+)?) bps", name)
    if m:
        return (f"ผลตอบแทนต่อปี @ {m.group(1)} bps", "pct", f"ผลตอบแทนทบต้นต่อปีหลังหักต้นทุน {m.group(1)} bps ต่อข้าง")
    if name in METHOD_DESC:
        return (name, "pct", f"ผลตอบแทนสุทธิของช่วงนั้น — {METHOD_DESC[name]}")
    return (name, "text", "ไม่มีคำอธิบาย")


# ----------------------------------------------------------------------------- glossary
GLOSSARY: list[tuple[str, str]] = [
    ("Momentum", "หุ้นที่ราคาขึ้นแรงในช่วง 12 เดือนก่อน (ไม่นับเดือนล่าสุด) มักขึ้นต่อ — งานวิจัย Jegadeesh–Titman 1993"),
    ("Low Vol", "หุ้นที่ราคาแกว่งน้อยมักให้ผลตอบแทนต่อความเสี่ยงดีกว่าที่ทฤษฎีคาด — งานวิจัย Blitz & van Vliet 2007"),
    ("Point-in-time", "ใช้รายชื่อสมาชิก S&P 500 ตามที่เป็นจริงในวันนั้น ไม่ใช้รายชื่อปัจจุบันย้อนหลัง (กันการรู้อนาคต)"),
    ("Rebalance", "ทุกวันทำการสุดท้ายของเดือน (T) คำนวณคะแนนจากข้อมูลถึงราคาปิดวัน T แล้วซื้อขายที่ราคาเปิดวันถัดไป (T+1)"),
    ("Quintile (Q1–Q5)", "แบ่งหุ้นเป็น 5 กลุ่มตามคะแนน กลุ่มละ 20%; Q5 คะแนนสูงสุด Q1 ต่ำสุด"),
    ("Sleeve", "พอร์ตย่อยของแต่ละสัญญาณ = หุ้นกลุ่ม Q5 ถือเท่ากันทุกตัว"),
    ("EW benchmark", "ตัวเทียบหลัก: ถือหุ้นทุกตัวที่ใช้ได้เท่ากัน ปรับพอร์ตทุกเดือนแบบเดียวกัน"),
    ("Rank IC", "สหสัมพันธ์แบบอันดับระหว่างคะแนนกับผลตอบแทนเดือนถัดไป วัดว่าคะแนนจัดลำดับหุ้นถูกแค่ไหน"),
    ("ICIR", "IC เฉลี่ยหารความแกว่งของ IC (ต่อปี) วัดความสม่ำเสมอของสัญญาณ"),
    ("Newey–West t", "ค่า t ที่ปรับผลที่ข้อมูลเดือนติดกันคล้ายกัน ใช้ตัดสินว่าค่าเฉลี่ยต่างจากศูนย์จริงหรือเป็นโชค"),
    ("Q5 − Q1", "ผลตอบแทนกลุ่มบนสุดลบกลุ่มล่างสุด แสดงพลังแยกหุ้นของสัญญาณ"),
    ("Market state", "สภาพตลาด 4 แบบ: ขาขึ้น/ขาลง (เทียบเส้นค่าเฉลี่ย 200 วัน) คูณ สงบ/ผันผวนสูง (ผันผวน 21 วันเกิน percentile 80 ของ 3 ปีก่อนหรือไม่)"),
    ("Episode", "ช่วงเดือนติดกันที่ตลาดอยู่ในสภาพเดียวกัน ใช้นับว่าเห็นเหตุการณ์นั้นซ้ำกี่ครั้ง"),
    ("RS63", "ความแรงเทียบกัน: ผลงาน 63 วันของพอร์ต Momentum เกินตลาด ลบของพอร์ต Low Vol; บวก = Momentum แรงกว่า"),
    ("ActiveDD21", "ความเสียหายช่วงแพ้ตลาดใน 21 วันล่าสุด ใช้อธิบายเท่านั้น ไม่ใช้กำหนดน้ำหนัก"),
    ("static / market_only / factor_only / both", "4 วิธีผสมสองพอร์ต: คงที่ 50/50, ปรับตามสภาพตลาด, ปรับตามสัญญาณที่แรงกว่า, และเฉลี่ยสองแบบ"),
    ("static_matched", "ตัวเทียบที่ใช้น้ำหนักคงที่เท่าค่าเฉลี่ยของวิธีปรับน้ำหนัก แยกว่ากำไรมาจากการจับจังหวะหรือแค่ถือ Momentum มากกว่า (ลงทุนจริงไม่ได้)"),
    ("Sharpe", "ผลตอบแทนที่เกินดอกเบี้ยไร้ความเสี่ยงหารความผันผวน = ผลตอบแทนต่อหนึ่งหน่วยความเสี่ยง"),
    ("CAGR", "ผลตอบแทนเฉลี่ยแบบทบต้นต่อปี"),
    ("Max drawdown", "การลดลงมากที่สุดจากจุดสูงสุดเดิมของพอร์ต"),
    ("Turnover", "สัดส่วนพอร์ตที่ต้องซื้อขายในการปรับพอร์ตแต่ละครั้ง ยิ่งสูงยิ่งเสียต้นทุนมาก"),
    ("bps", "basis point = 0.01%; ต้นทุน 7 bps ต่อข้าง = เสีย 0.07% ของมูลค่าที่ซื้อหรือขาย"),
    ("Break-even cost", "ต้นทุนซื้อขายสูงสุดที่วิธีนั้นยังชนะการถือหุ้นทุกตัวเท่ากัน"),
    ("Haircut", "สมมติราคาขายหุ้นที่ถูกถอดจากตลาด: base = ราคาปิดสุดท้าย; stress = ต่ำกว่านั้น 30%"),
    ("DSR", "Deflated Sharpe Ratio: ความน่าจะเป็นที่ Sharpe ดีจริง หลังหักผลจากการลองหลายแบบ (นับจาก ledger)"),
    ("p-value", "โอกาสเห็นผลอย่างน้อยเท่านี้ถ้าความจริงไม่มีผล ยิ่งต่ำยิ่งเชื่อได้"),
    ("Block bootstrap", "สุ่มหยิบข้อมูลรายเดือนเป็นช่อง ๆ ละ 6 เดือนซ้ำหลายพันครั้ง เพื่อประเมินว่าผลที่เห็นอาจเกิดจากโชคแค่ไหน"),
    ("Train / Validation / Holdout", "แบ่งเวลาเป็น 3 ช่วง: train (2001–2010) ใช้พัฒนา, validation (2011–2018) ใช้ยืนยัน, holdout (2019–ปัจจุบัน) ปิดผนึกไว้เปิดครั้งเดียวตอนท้าย"),
    ("Ledger", "บันทึกทุกการรัน backtest บนข้อมูลจริง (ห้ามแก้ห้ามลบ) ใช้นับจำนวนครั้งที่ลองเพื่อคำนวณ DSR"),
    ("Gate G0–G4", "เกณฑ์ที่โค้ดใช้ตัดสินผล: G0 ความถูกต้อง, G1 สัญญาณใช้ได้, G3a ผลต่างตามสภาพตลาด, G3b การปรับน้ำหนักมีมูลค่า, G4 การทดลองของ Agent"),
    ("MOCK AGENT", "Agent จำลองที่เสนอการทดลองตามค่าตั้งต้นใน config ไม่ได้เรียก AI จริง"),
    ("Fixture", "ตลาดจำลองสำหรับทดสอบโปรแกรม ตัวเลขไม่มีความหมายทางการลงทุน"),
    ("Coverage", "สัดส่วนหุ้นสมาชิกดัชนีที่มีข้อมูลราคา; ข้อมูลฟรีขาดหุ้นที่ถูกถอดไปแล้วเป็นส่วนใหญ่"),
    ("Suspect series", "หุ้นที่ข้อมูลใน Yahoo น่าจะเป็นหลักทรัพย์อื่นที่ใช้ชื่อย่อซ้ำ (ซื้อขายน้อยผิดปกติ) รอคุณตัดสินใจตัดออก"),
]


# ----------------------------------------------------------------------------- verdicts
def _lookup(m, path):
    cur = m
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _answer(ok, yes: str, no: str) -> str:
    if ok is None:
        return "ยังตัดสินไม่ได้ — ยังไม่ได้รัน gates"
    return yes if ok else no


def verdicts(train: dict, validation: dict, gates: dict | None, g4: dict | None, cfg, variant: dict | None = None) -> list:
    g = cfg.gates
    src = {"train": train, "validation": validation, "variant": variant}
    out = []

    def V(run, path, kind):
        values.append((run, path, kind))
        return fmt_value(kind, _lookup(src[run], path))

    values: list = []
    g0 = bool(train["g0"]["pass"]) and bool(validation["g0"]["pass"])
    out.append({"key": "G0", "question": "การคำนวณเชื่อถือได้ไหม?", "ok": g0,
                "answer": "เชื่อถือได้ — ผ่าน G0" if g0 else "ไม่ผ่าน G0 — อย่าใช้ตัวเลขของ run นี้",
                "evidence": "บัญชีพอร์ตตรงกันทุกวัน รันซ้ำได้ผลเดิม น้ำหนักรวมเท่ากับ 1 และไม่แตะข้อมูล holdout",
                "values": []})

    for f, name in (("mom", "Momentum"), ("lv", "Low Vol")):
        values = []
        ev = (f"ช่วง train: IC เฉลี่ย {V('train', f'factors.{f}.ic.mean', 'num3')} "
              f"(t = {V('train', f'factors.{f}.ic.nw_t', 'num2')}), Q5 − Q1 "
              f"{V('train', f'factors.{f}.q5_q1.mean', 'pct')} ต่อเดือน "
              f"(t = {V('train', f'factors.{f}.q5_q1.nw_t', 'num2')}); ช่วง validation: IC เฉลี่ย "
              f"{V('validation', f'factors.{f}.ic.mean', 'num3')}. ผ่านเมื่อ IC และ Q5 − Q1 ช่วง train เป็นบวกโดยมี "
              f"t อย่างน้อย {g.t_known:g} และ IC ช่วง validation มากกว่า 0")
        ok = None if gates is None else bool(gates["G1"][f]["pass"])
        out.append({"key": f"G1_{f}", "question": f"{name} ใช้จัดอันดับหุ้นได้ไหม?", "ok": ok,
                    "answer": _answer(ok, "ใช้ได้ — ผ่าน G1", "ยังไม่ได้ — ไม่ผ่าน G1"), "evidence": ev, "values": values})

    values = []
    ev = (f"Momentum Q5 − Q1 ตอนขาขึ้นลบตอนขาลง: ช่วง train {V('train', 'primary_contrast.diff', 'pct')} ต่อเดือน "
          f"(p = {V('train', 'primary_contrast.p_one_sided', 'num3')}, เดือนขาลง "
          f"{V('train', 'primary_contrast.down_months', 'int')} เดือน "
          f"{V('train', 'primary_contrast.down_episodes', 'int')} ช่วง); ช่วง validation "
          f"{V('validation', 'primary_contrast.diff', 'pct')} (p = {V('validation', 'primary_contrast.p_one_sided', 'num3')}, "
          f"เดือนขาลง {V('validation', 'primary_contrast.down_months', 'int')} เดือน "
          f"{V('validation', 'primary_contrast.down_episodes', 'int')} ช่วง). ผ่านเมื่อ p ต่ำกว่า {g.p_state:g} ทั้งสองช่วง "
          f"และมีอย่างน้อย {g.state_min_months} เดือนกับ {g.state_min_episodes} ช่วงในทั้งขาขึ้นและขาลง")
    ok = None if gates is None else bool(gates["G3a"]["pass"])
    out.append({"key": "G3a", "question": "Momentum ได้ผลต่างกันระหว่างตลาดขาขึ้นกับขาลงจริงไหม?", "ok": ok,
                "answer": _answer(ok, "จริง — ผ่าน G3a", "ยังสรุปไม่ได้ — ไม่ผ่าน G3a"), "evidence": ev, "values": values})

    values = []
    parts = []
    for d in ("market_only", "factor_only", "both"):
        if d not in validation["methods"]:
            continue
        parts.append(f"{d}: Sharpe สุทธิต่อปีช่วง validation {V('validation', f'methods.{d}.net.sharpe_ann', 'num2')} "
                     f"เทียบ static {V('validation', 'methods.static.net.sharpe_ann', 'num2')}, ช่วง train p = "
                     f"{V('train', f'timing_value.{d}.vs_static.p_one_sided', 'num3')}")
    ev = "; ".join(parts) + (f". ผ่านเมื่อช่วง train ชนะทั้ง static และ static_matched ด้วย p ต่ำกว่า {g.p_timing:g}, "
                             f"ช่วง validation ยังชนะทั้งคู่ และ DSR อย่างน้อย {g.dsr_min:g} ทั้งสองช่วง")
    passed = [] if gates is None else [d for d, r in gates["G3b"].items() if r["pass"]]
    ok = None if gates is None else bool(passed)
    out.append({"key": "G3b", "question": "ปรับน้ำหนักตามสภาพตลาดดีกว่าผสมคงที่ไหม?", "ok": ok,
                "answer": _answer(ok, "ดีกว่า — ผ่าน G3b: " + ", ".join(passed), "ยังไม่ดีกว่าอย่างมีนัยสำคัญ — ไม่มีวิธีไหนผ่าน G3b"),
                "evidence": ev, "values": values})

    values = []
    if variant is None or g4 is None:
        out.append({"key": "G4", "question": "กฎที่ Agent เสนอช่วยไหม?", "ok": None, "answer": "ยังไม่มีการทดลองของ Agent",
                    "evidence": "รัน run_lab.py agent หลังจากมี run train และ validation", "values": []})
    else:
        exp = variant["experiment"]
        rule = ", ".join(f"{k} = {v:g}" for k, v in exp["params"].items())
        ev = (f"กฎ {exp['type']} ({rule}): ส่วนต่าง Sharpe รายเดือนเทียบ run แม่ "
              f"{V('variant', 'vs_parent.diff', 'num3')} (p = {V('variant', 'vs_parent.p_one_sided', 'num3')}); "
              f"ครึ่งแรกของ validation {V('variant', 'vs_parent.halves.0', 'num3')}, ครึ่งหลัง "
              f"{V('variant', 'vs_parent.halves.1', 'num3')}; DSR {V('variant', 'methods.static.dsr.dsr', 'num3')}. "
              f"ผ่านเมื่อดีกว่าด้วย p ต่ำกว่า {g.p_timing:g} ดีกว่าทั้งสองครึ่ง DSR อย่างน้อย {g.dsr_min:g} และผู้ตรวจไม่ veto")
        ok = bool(g4["pass"])
        out.append({"key": "G4", "question": "กฎที่ Agent เสนอช่วยไหม?", "ok": ok,
                    "answer": "ช่วย — ผ่าน G4" if ok else "ยังไม่ช่วยอย่างมีนัยสำคัญ — ไม่ผ่าน G4", "evidence": ev,
                    "values": values})
    return out


# ----------------------------------------------------------------------------- real vs simulated
def source_rows(*, fixture: bool, snapshot_id, data_end, agent_mock: bool, agent_source: str, holdout_open: bool) -> list:
    kind = "ข้อมูลจำลอง" if fixture else "ข้อมูลจริง"
    rows = [
        {"part": "ราคาหุ้น ดัชนี และดอกเบี้ย",
         "data": ("ข้อมูลจำลอง: ตลาดสังเคราะห์ที่โปรแกรมสร้างขึ้น (ผลเหมือนเดิมทุกครั้ง)" if fixture else
                  f"ข้อมูลจริง: ราคาจาก Yahoo Finance, ดอกเบี้ยพันธบัตร 3 เดือนจาก FRED, ปัจจัย Momentum ของ Ken French "
                  f"— snapshot {snapshot_id} ข้อมูลถึง {data_end}"),
         "note": ("ใช้ตรวจว่าโปรแกรมทำงานถูก ตัวเลขไม่มีความหมายทางการลงทุน" if fixture else
                  "ข้อมูลฟรีไม่มีราคาหุ้นที่ถูกถอดออกจากตลาดส่วนใหญ่ ผลจึงเอียงไปทางหุ้นที่รอด")},
        {"part": "รายชื่อสมาชิก S&P 500",
         "data": ("รายชื่อจำลอง มีทั้งการเปลี่ยนชื่อ ถูกถอด และชื่อซ้ำ ไว้ทดสอบ" if fixture else
                  "ข้อมูลจริงย้อนหลังตามที่เป็นจริงในแต่ละวัน (ที่เก็บ fja05680/sp500)"),
         "note": "ใช้รายชื่อ ณ วันนั้นจริง ไม่ใช้รายชื่อปัจจุบันย้อนหลัง"},
        {"part": "ตัวเลขในแท็บ 1–3 (คะแนน, IC, ผลตอบแทน, Gate)",
         "data": f"คำนวณจริงทุกตัวจาก{kind}ในแถวบน", "note": "ทุกตัวเลขอ่านจาก metrics.json ของ run"},
        {"part": "การทดลองของ Agent (แท็บ 4)",
         "data": ("MOCK: ข้อเสนอการทดลองมาจากค่าตั้งต้นใน config ไม่ได้มาจาก AI" if agent_mock else
                  f"AI จริง: {agent_source}"),
         "note": f"ผล backtest ของการทดลองคำนวณจริงจาก{kind}"},
        {"part": "Holdout (2019 ถึงปัจจุบัน)",
         "data": "เปิดแล้ว ดูผลในแท็บ Holdout" if holdout_open else "ปิดผนึก ยังไม่มีใครเห็นผล เปิดได้ครั้งเดียวตอนท้าย",
         "note": "กันไม่ให้ปรับสูตรจนเข้ากับข้อมูลที่จะใช้ตัดสินจริง"},
        {"part": "ชุดทดสอบอัตโนมัติ (pytest)", "data": "ใช้ข้อมูลจำลองทั้งหมด ไม่เรียก AI และไม่แตะข้อมูลจริง",
         "note": "ตรวจสูตร การกันข้อมูลอนาคต และการคำนวณบัญชีพอร์ต"},
    ]
    return rows
