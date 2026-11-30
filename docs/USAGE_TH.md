# คู่มือใช้งาน S&P 500 Factor Lab (ภาษาไทย)

ระบบนี้เลือกหุ้นใน S&P 500 ทุกสิ้นเดือนด้วย 2 สัญญาณ คือ Momentum (ขึ้นแรงช่วง 12 เดือน ไม่นับเดือนล่าสุด)
และ Low Vol (ความผันผวน 63 วันต่ำ) แล้วถือกลุ่มบนสุด (Q5) ของแต่ละสัญญาณ ผสม 2 กลุ่มด้วย 4 วิธีตามสภาพตลาด
หักต้นทุนซื้อขาย 7 bps แล้วให้ **โค้ดเป็นคนตัดสิน** ผ่าน Gate G0–G4 ว่าวิธีไหนได้ผลจริง
มี Agent (Claude หรือ GPT) ลองเปลี่ยนกฎ 1 ข้อให้ดูเป็นตัวอย่าง และมีแอปไว้ดูผลทั้งหมด

ทุกคำสั่งด้านล่างพิมพ์ใน PowerShell ที่โฟลเดอร์โปรเจกต์ `C:\code\projact_Portfolio\Factor research`

---

## 0. ทางเข้าเดียว: `start_lab.bat`

ดับเบิลคลิก `start_lab.bat` ในโฟลเดอร์โปรเจกต์ แล้วเลือก 1, 2, 3 หรือ 4:

| เลือก | ทำอะไร |
|---|---|
| 1 ดูผลจริงที่มีอยู่ | เปิดหน้าเว็บด้วยผล train / validation จริงล่าสุด อ่านอย่างเดียว ไม่รันอะไรใหม่ |
| 2 เดโมข้อมูลจำลอง | สร้างตลาดจำลอง แล้วรันตั้งแต่ต้นจนจบ (fetch, build, วงจรวิจัยของ agent ซึ่งรวม baseline และ gates, agent แบบ MOCK) ไม่ใช้เน็ต |
| 3 baseline จริง | รัน backtest จริงจาก snapshot เดิม ถ้า config และ snapshot ไม่เปลี่ยน ระบบใช้คู่รันเดิมและไม่เพิ่ม trial (ใส่ `--force` ถ้าต้องการรันคู่ใหม่) |
| 4 วงจรวิจัยของ agent | รันครบวงจรบนข้อมูลจริง: ตรวจข้อมูล, baseline, วนรอบค้นหาสูตร, สูตรสุ่มเทียบ, ยืนยันบน validation, walk-forward, รายงาน ระบบถามยืนยันก่อน เพราะทุกสูตรที่ทดสอบนับเป็น trial |

ระบบพิมพ์ run ID ให้ แล้วเปิดหน้าเว็บที่พอร์ตว่างตัวแรกตั้งแต่ 8502 ปิดด้วย Ctrl+C ในหน้าต่างนั้น
ถ้าพิมพ์ในเทอร์มินัล ระบุโหมดได้เลย เช่น `.\start_lab.bat view`

## 1. เตรียมเครื่อง (ทำครั้งเดียว)

```powershell
uv sync
```

ตรวจว่าทุกอย่างทำงาน (ใช้เวลาราว 3–4 นาที):

```powershell
uv run pytest -q
```

ต้องเห็น `passed` ทั้งหมด ไม่มี `failed`

---

## 2. ลองเล่นด้วยตลาดจำลองก่อน (ไม่ใช้เน็ต ไม่ใช้ข้อมูลจริง)

ตลาดจำลองมีหุ้น 80 ตัว มีเคสพิเศษครบ (แตกพาร์ ปันผล หุ้นถูกถอด ฯลฯ) ผลทั้งหมดเขียนไว้ใน `runs_fixture\`
ไม่ปนกับข้อมูลจริง

```powershell
uv run python run_lab.py fetch --fixture
uv run python run_lab.py build --fixture
uv run python run_lab.py backtest --period train --fixture
uv run python run_lab.py backtest --period validation --fixture
uv run python run_lab.py gates --latest --fixture
uv run python run_lab.py agent --fixture
```

เปิดแอป:

```powershell
uv run streamlit run app.py
```

เบราว์เซอร์จะเปิดที่ http://localhost:8501 → แถบซ้ายเลือก **Fixture** แล้วดู 4 หัวข้อ
(เลือกเดือน / อันดับมีความหมายไหม / สภาพตลาดช่วยไหม / การทดลองของ Agent) กด `Ctrl+C` ใน PowerShell เพื่อปิด

---

## 3. ใช้ข้อมูลจริง

**สถานะตอนนี้:** ดึงข้อมูลจริงแล้ว (snapshot `20261127-e9c8ef10` ข้อมูลถึง 2026-11-25)
และสร้าง panel แล้ว แต่คำสั่ง `backtest`, `gates`, `agent` บนข้อมูลจริง **จะปฏิเสธการทำงาน**
จนกว่าคุณจะทำขั้นที่ 3.1 และ 3.2 ให้ครบ นี่เป็นกฎของงานวิจัย (ล็อกสมมติฐานก่อนดูผล)
ผม (Claude) แก้ `human_checks.yaml` หรือสร้าง tag ให้ไม่ได้ ต้องเป็นคุณเท่านั้น

### 3.1 ยืนยันสมมติฐานล่วงหน้า (prereg)

1. เปิด `prereg.md` อ่านตารางบนสุด (C1–C3 และ I1–I3) เทียบกับ Master Spec ของคุณ ถ้าไม่ตรงให้แก้ก่อน
2. เปิด `human_checks.yaml` แก้บรรทัด `prereg_approved: false` เป็น `true`
3. บันทึกและติด tag:

```powershell
git add human_checks.yaml prereg.md
```

```powershell
git commit -m "prereg approved"
```

```powershell
git tag prereg-v1
```

### 3.2 ตรวจข้อมูล

1. เปิด `reports\coverage_report.html` ในเบราว์เซอร์ อ่านว่าแต่ละปีมีราคาหุ้นกี่ % (ปี 2001 ราว 49% ปี 2018 ราว 81%
   เพราะข้อมูลฟรีไม่มีหุ้นที่ถูกถอดออกจากตลาด)
2. ดูหัวข้อ **Suspect series** มีหุ้น 11 ตัวที่ข้อมูลใน Yahoo น่าจะเป็นหลักทรัพย์อื่นที่ใช้ชื่อย่อซ้ำ
   (เช่น GR ใน Yahoo ราคาราว 5 ดอลลาร์ ซื้อขายวันละไม่กี่พันหุ้น ไม่ใช่ Goodrich ตัวจริง)
   ถ้าเห็นด้วยว่าควรตัดทิ้ง:

```powershell
Copy-Item data\overrides_suggested.csv data\overrides.csv
```

   แล้วเปิด `data\overrides.csv` ลบแถวของตัวที่คุณ **ไม่** อยากตัดออก (เก็บแถวหัวตารางไว้)
3. เปิด `data\ticker_map_candidates.csv` หาแถวที่เป็น **การเปลี่ยนชื่อย่อจริง** (บริษัทเดิม ชื่อย่อใหม่)
   ส่วนใหญ่ในไฟล์เป็นการสลับหุ้นเข้า–ออกดัชนี ไม่ใช่การเปลี่ยนชื่อ คัดเฉพาะแถวที่ใช่ไปไว้ใน
   `data\ticker_map.csv` (ต้องมีคอลัมน์ `old,new`)

```powershell
Copy-Item data\ticker_map_candidates.csv data\ticker_map.csv
```

   แล้วลบแถวที่ไม่ใช่การเปลี่ยนชื่อออก
4. สร้าง panel ใหม่ให้รวมการแก้ไข:

```powershell
uv run python run_lab.py build
```

5. เปิด `human_checks.yaml` แก้ `ticker_map_confirmed: true` และ `coverage_accepted: true` แล้วบันทึก

### 3.3 รัน backtest จริงและดูผล

```powershell
uv run python run_lab.py backtest --period train
uv run python run_lab.py backtest --period validation
uv run python run_lab.py gates --latest
uv run streamlit run app.py
```

ในแอปเลือก **Real data** ทุกการรัน backtest ถูกนับเป็น 1 trial ใน `runs\ledger.csv` (ใช้คำนวณ DSR)
จึงไม่ควรรันซ้ำเล่น ๆ ถ้าจะทดลองแก้โค้ดให้ใช้ `--fixture`

ทุก backtest เขียนไฟล์ `by_year.csv` (ผลแยกรายปี) ให้อัตโนมัติ ถ้าเป็น run เก่าที่ยังไม่มีไฟล์นี้ ให้รัน
คำสั่งนี้ (อ่านไฟล์ผลเดิมเท่านั้น ไม่นับเป็นการลองใหม่):

```powershell
uv run python run_lab.py breakdown
```

### 3.4 (ไม่บังคับ) ตรวจสูตรด้วยมือ

เปิด `reports\hand_trace\2010-12-31\INSTRUCTIONS.md` ทำตามขั้นตอนใน Excel กับหุ้น 3 ตัว (AAPL, A, GR)
ถ้าตัวเลขตรงกัน ให้แก้ `hand_trace_verified: true` ป้าย "สูตรยังไม่ได้ตรวจด้วยมือ" ในแอปจะหายไป

---

## 4. ใช้ Agent กับ Claude หรือ GPT

ถ้ายังไม่เปิดสิทธิ์ ระบบจะใช้ **MOCK AGENT** (เสนอการทดลองตามค่าตั้งต้นในไฟล์ config ไม่เรียก AI จริง)
และบอกเหตุผลทุกครั้ง

1. สร้างไฟล์ `.env` จากตัวอย่าง:

```powershell
Copy-Item .env.example .env
```

2. เปิด `.env` ใส่คีย์ของเจ้าที่จะใช้ (ใส่เจ้าเดียวหรือทั้งสองก็ได้)
   - Claude: `ANTHROPIC_API_KEY=...`
   - GPT: `OPENAI_API_KEY=...`
3. เปิด `human_checks.yaml` แก้ `agent_real_allowed: true`
4. รัน (ต้องรัน backtest train และ validation ก่อน):

```powershell
uv run python run_lab.py agent --provider anthropic
```

หรือใช้ GPT:

```powershell
uv run python run_lab.py agent --provider openai
```

ถ้าไม่ใส่ `--provider` ระบบจะใช้ค่า `agent.provider` ใน `config\experiment.yaml` (ตั้งไว้เป็น `anthropic`)

**ข้อควรรู้:** Agent ทดลองได้ 1 ครั้งต่อ run แม่ (`budget_per_session: 1`) ตอนนี้ run validation
`20261127T154215_validation` ถูกใช้ไปแล้วกับ MOCK AGENT ถ้าจะลอง Claude หรือ GPT จริง ต้องมี run แม่ใหม่
(รัน `backtest --period validation` อีกครั้ง ซึ่งนับเป็น trial เพิ่มใน ledger) หรือเพิ่ม `budget_per_session`
ใน config (เปลี่ยน config ต้องติด tag `prereg-v1` ใหม่ตามขั้น 3.1)

| ผู้ให้บริการ | โมเดลที่เสนอการทดลอง | โมเดลที่ตรวจ memo | ราคาโดยประมาณ (ต่อ 1 ล้าน token เข้า/ออก) |
|---|---|---|---|
| Claude | `claude-sonnet-5-5` | `claude-haiku-5-5` | $2 / $10 และ $0.10 / $0.50 |
| GPT | `gpt-6.2-sol` | `gpt-6-luna` | $2 / $10 และ $0.10 / $0.50 |

เปลี่ยนโมเดลได้ที่ `agent.model`, `agent.reviewer_model` (Claude) และ `agent.openai_model`,
`agent.openai_reviewer_model` (GPT) ใน `config\experiment.yaml` ระบบจะหยุดถ้าการเรียก 1 ครั้งเกิน
`agent.max_usd_per_call` (1 ดอลลาร์)

สิ่งที่ Agent ได้เห็น: ตารางสรุปเท่านั้น ไม่มีชื่อหุ้น ไม่มีวันที่ ไม่มีข้อมูล holdout
Agent เสนอได้เฉพาะการทดลองในทะเบียน (`hold_buffer` = 0.25, 0.30 หรือ 0.40) บนช่วง validation
ได้ 1 ครั้งต่อ 1 run แม่ ผลตัดสินด้วย Gate G4 ส่วนผู้ตรวจ (reviewer) ทำได้แค่ยับยั้ง (veto) ทำให้ผ่านไม่ได้

---

## 4.5 ค้นหาปัจจัยใหม่ด้วย AI (ส่วนขยาย E5)

ให้ AI (Claude หรือ GPT) เสนอสูตรปัจจัยใหม่ แล้วให้ระบบคำนวณและตัดสินด้วยเกณฑ์ G5 ที่เข้มกว่าเดิม

**ลองกับตลาดจำลองก่อน (ไม่ต้องมีคีย์):**

```powershell
uv run python run_lab.py mine run --provider mock --fixture
```

```powershell
uv run python run_lab.py mine eval --expr "-ts_sum(ret, 21)" --fixture
```

```powershell
uv run python run_lab.py mine confirm --fixture
```

```powershell
uv run python run_lab.py mine report --fixture
```

**ใช้กับข้อมูลจริง** ต้องทำ 2 อย่างก่อน (ระบบจะปฏิเสธจนกว่าจะครบ):
1. อ่านหัวข้อ "Addendum E5" ใน `prereg.md` แก้ได้ตามต้องการ แล้ว commit และย้าย tag: `git tag -f prereg-v1`
2. รัน `build` ใหม่หนึ่งครั้งเพื่อเพิ่มคอลัมน์ราคาสูงสุด/ต่ำสุด (ไม่ต้องดาวน์โหลดใหม่)

```powershell
uv run python run_lab.py build
```

จากนั้นรันด้วย AI จริง (ต้องเปิด `agent_real_allowed: true` และมีคีย์ใน `.env` แบบเดียวกับข้อ 4):

```powershell
uv run python run_lab.py mine run --provider anthropic
```

| คำสั่ง | ทำอะไร |
|---|---|
| `mine run --provider anthropic\|openai\|mock [--rounds N]` | ถาม AI เป็นรอบ ๆ รอบละไม่เกิน `mining.per_round` สูตร หยุดเมื่อครบรอบ ครบ `max_candidates` หรือครบงบ `max_usd_per_session` |
| `mine eval --expr "<สูตร>"` | ทดสอบสูตรที่คุณเขียนเอง (ใส่ `--expr` ซ้ำได้หลายสูตร) |
| `mine confirm` | ล็อก shortlist ของสูตรที่ผ่าน G5 แล้วทดสอบบน validation **ครั้งเดียว** |
| `mine report [--expr "<สูตร>"]` | สร้างรายงาน Alphalens (ช่วง train ไม่หักต้นทุน) ไม่นับเป็นการลอง |

สิ่งที่ควรรู้:
- **ทุกสูตรนับเป็นการลอง 1 ครั้งใน ledger** รวมสูตรที่ผิดหรือซ้ำ ยิ่งลองมาก DSR ยิ่งเข้ม สูตรที่เคยผ่านอาจหลุดตอนล็อก shortlist
- AI เห็นเฉพาะผลรวมช่วง train ของสูตรที่ลองแล้ว ไม่เห็นวันที่ ชื่อหุ้น หรือผล validation / holdout
- ค่าใช้จ่ายต่อการรันจำกัดด้วย `mining.max_usd_per_session` ใน `config/experiment.yaml` (ค่าเริ่มต้น 5 USD)
- ผลดูได้ในแอป แท็บ "AI หาสูตรใหม่"

---

## 4.6 วงจรวิจัยของ agent (ส่วนขยาย E7)

คำสั่งเดียวรันทุกขั้นตามลำดับ และหยุดแล้วรันต่อได้โดยไม่เพิ่ม trial ของงานที่เสร็จแล้ว

**ลองกับตลาดจำลอง (ไม่ต้องมีคีย์):**

```powershell
uv run python run_lab.py research --fixture --provider mock
```

**ข้อมูลจริง** (ต้องให้คุณอนุมัติ Addendum E5, E6 และ E7 ใน `prereg.md` แล้ว `git tag -f prereg-v1` ก่อน):

```powershell
uv run python run_lab.py research
```

| ขั้น | ทำอะไร | ผลลัพธ์ |
|---|---|---|
| ตรวจข้อมูล | ตรวจว่ามี panel และวัดความเอียงของข้อมูล | `reports/survivorship.json` |
| baseline และ gates | ใช้คู่รันเดิมถ้า config และ snapshot ไม่เปลี่ยน ไม่งั้นรันใหม่ | `runs/<run_id>/`, `gates.json`, `diagnostics_posthoc.json` |
| วนรอบค้นหาสูตร | ผู้เสนอเสนอสูตร → ผู้วิจารณ์ยับยั้งได้ก่อนทดสอบ → โค้ดคำนวณและตัดสินด้วย G5 → ผู้สรุปเขียนบทเรียน | `runs/mining/<session>/`, `lessons.md`, `trace.jsonl` |
| สูตรสุ่มเทียบ | G5p ของสูตรที่ผ่าน G5 และอัตราผ่านของสูตรสุ่ม | `runs/mining_placebo/` |
| ยืนยันบน validation | ล็อก shortlist แล้วทดสอบครั้งเดียว (ข้ามพร้อมเหตุผลถ้าไม่มีสูตรผ่าน) | `runs/mining_confirm/` |
| walk-forward | เลือกวิธีผสมที่ดีที่สุดจากอดีตทุกสิ้นปี แล้วถือปีถัดไป | `runs/walkforward/` |
| รายงาน | รายงานภาษาอังกฤษ ทุกตัวเลขมาจากไฟล์ผล | `runs/research/<session>/report.md` |

- รันต่อหลังสะดุด: `uv run python run_lab.py research --resume latest`
- ภาษาสูตรมี **กฎหน่วย**: ราคาและปริมาณในข้อมูลถูกปรับย้อนหลัง ณ วันดาวน์โหลด จึงใช้ระดับราคาหรือปริมาณตรง ๆ ไม่ได้
  ต้องอยู่ในรูปอัตราส่วนของหุ้นตัวเดียวกัน เช่น `adj_close / ts_mean(adj_close, 50)` ใช้ได้ แต่ `rank(adj_close)` ถูกปฏิเสธ
- ป้าย **"ทดสอบไม่ได้บนข้อมูลนี้"** ขึ้นข้างผล G1 และ G5 เมื่อข้อมูลขาดราคาของหุ้นที่ออกจากดัชนีมากเกินเกณฑ์
  (`research.exit_coverage_min`) ผลผ่านหรือไม่ผ่านของเกณฑ์ไม่เปลี่ยน แต่ต้องอ่านคู่กับป้ายนี้
- ตัวเลขใน "ตัวเลขประกอบ (คิดเพิ่มหลังเห็นผล)" ไม่ใช่เกณฑ์ ใช้ประกอบการอ่านผลเท่านั้น

คำสั่งย่อยที่รันแยกได้:

```
run_lab.py walkforward [--fixture]        # E6.1 ของคู่รันล่าสุด (รันซ้ำไม่เพิ่ม trial)
run_lab.py mine placebo [--fixture]       # E6.2: G5p และสูตรสุ่มเทียบ
run_lab.py tickermap suggest              # จัดกลุ่มผู้สมัคร ticker map ให้คุณตรวจ (ไม่แตะ ticker_map.csv)
run_lab.py readme-table                   # สร้างตารางผลใน README.md จากไฟล์ผล
```

## 4.7 ทดสอบไปข้างหน้า (หลังเปิด holdout แล้วเท่านั้น)

บันทึกพอร์ตเป้าหมายของเดือนนี้ไว้ก่อน แล้ววัดผลจริงเมื่อเวลาผ่านไป เป็นหลักฐานเดียวที่สะอาดบนข้อมูลฟรี
เพราะสมาชิกดัชนีปัจจุบันมีราคาครบ และ AI ไม่มีทางรู้อนาคต

```powershell
uv run python run_lab.py forward record
```

```powershell
uv run python run_lab.py forward score
```

- `record` ทำได้เดือนละครั้ง ไม่เขียนทับ บันทึกพอร์ต Momentum, Low Vol, แบ่งครึ่ง และสูตรที่ยืนยันแล้ว ลง `forward/<ปี-เดือน>/`
- `score` วัดผลตอบแทนจริงของเดือนที่มีการบันทึกเดือนถัดไปแล้ว เทียบกับการถือสมาชิกทุกตัวเท่ากันและ SPY ลง `forward/scores.csv`
- ผลไปข้างหน้าไม่เข้าเกณฑ์ใด และต้องอ่านคู่กับจำนวนเดือนที่สะสมได้ ไม่กี่เดือนแรกยังสรุปอะไรไม่ได้
- รายชื่อสมาชิกมาจาก snapshot ที่ตรึงไว้ จึงค่อย ๆ ล้าสมัยจนกว่าจะดึง snapshot ใหม่

---

## 5. เปิด Holdout (ทำได้ครั้งเดียว)

ข้อมูลตั้งแต่ปี 2019 ถูกปิดผนึกไว้ ทำขั้นนี้เมื่อพร้อมสรุปงานเท่านั้น

1. คัดลอกแม่แบบแผน แล้วเขียนสิ่งที่คาดหวังและเกณฑ์ตัดสิน **ก่อน** เปิดดู:

```powershell
Copy-Item docs\holdout_plan.example.md holdout_plan.md
```

2. ใส่ค่า sha256 ของไฟล์ config ลงในแผน (คำสั่งนี้แสดงค่า):

```powershell
(Get-FileHash config\experiment.yaml).Hash.ToLower()
```

3. บันทึกและติด tag แล้วรัน (ระบบจะให้พิมพ์ 8 ตัวแรกของ sha256 ของแผนเพื่อยืนยัน):

```powershell
git add holdout_plan.md
```

```powershell
git commit -m "holdout plan"
```

```powershell
git tag holdout-ready
```

```powershell
uv run python run_lab.py holdout --plan holdout_plan.md
```

ผลอยู่ที่ `holdout\report\` และแอปจะมีหัวข้อที่ 5 ระบบสร้าง `holdout\.lock` จึงรันซ้ำไม่ได้

---

## 6. อ่านผล Gate

| Gate | ผ่านเมื่อ | หมายความว่า |
|---|---|---|
| G0 | บัญชีพอร์ตถูกทุกวัน, รันซ้ำได้ผลเดิม, น้ำหนักรวม = 1, ไม่แตะ holdout | การคำนวณเชื่อถือได้ |
| G1 | IC และ Q5−Q1 เป็นบวก มีนัยสำคัญ (t ≥ 2) ใน train และ IC > 0 ใน validation | สัญญาณจัดอันดับหุ้นได้จริง |
| G3a | Momentum ตอนตลาดขาขึ้นดีกว่าตอนขาลงอย่างมีนัยสำคัญ (p < 0.05) และมีข้อมูลพอ | ผลของ Momentum ขึ้นกับสภาพตลาดจริง |
| G3b | วิธีปรับน้ำหนักตามสภาพตลาดชนะ static และ static_matched หลังหักต้นทุน, DSR ≥ 0.95 | การจับจังหวะเพิ่มมูลค่าจริง |
| G4 | การทดลองของ Agent ดีกว่า run แม่, เครื่องหมายเดียวกันทั้ง 2 ครึ่งของ validation, ไม่ถูก veto | กฎใหม่ของ Agent ช่วยได้ |

Gate ไม่ผ่าน = ผลการวิจัย ไม่ใช่โปรแกรมพัง

ป้ายเตือนในแอป:
- **ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น** — ข้อมูลราคาไม่ครบ (ปีที่แย่สุดต่ำกว่า 90%)
- **สูตรยังไม่ได้ตรวจด้วยมือ** — ยังไม่ได้ทำขั้น 3.4
- **MOCK AGENT** — การทดลองมาจากค่าตั้งต้น ไม่ได้มาจาก AI จริง
- **FIXTURE** — ตัวเลขมาจากตลาดจำลอง
- `static_matched_*` — ตัวเทียบเพื่อแยกผล ไม่ใช่กลยุทธ์ที่ลงทุนได้จริง

---

## 7. ปัญหาที่พบบ่อย

| ข้อความ | ทำอย่างไร |
|---|---|
| `real-data command refused` | ยังทำขั้น 3.1–3.2 ไม่ครบ ข้อความจะบอกว่าขาดอะไร |
| `no valid validation run` | รัน `backtest --period train` และ `--period validation` ก่อน |
| `proposal rejected ... duplicate` / `budget` | Agent ทดลองกับ run แม่นี้ไปแล้ว (ได้ 1 ครั้งต่อ run แม่) |
| `MOCK AGENT ... (OPENAI_API_KEY is not set)` | ยังไม่ได้ใส่คีย์ใน `.env` หรือใส่ผิดชื่อ |
| `prereg.md at tag prereg-v1 has no 'Addendum E5'` | ยังไม่ได้อนุมัติส่วนขยาย E5: ดูข้อ 4.5 |
| `the processed panel lacks adj_high, adj_low` | รัน `build` ใหม่หนึ่งครั้ง (ไม่ต้องดาวน์โหลด) |
| `no G5 passer still has DSR >= 0.95` | ลองสูตรเพิ่มแล้ว DSR ของสูตรเดิมเข้มขึ้นจนไม่ผ่าน ยังยืนยันไม่ได้ |
| `fetch` ได้หุ้นน้อยผิดปกติ | Yahoo จำกัดการดึงข้อมูล รอสักพักแล้วรัน `fetch` ซ้ำ ระบบดึงต่อจากที่ค้างไว้ |

## 8. ไฟล์สำคัญ

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `human_checks.yaml` | สวิตช์ที่คุณเป็นคนเปิดเอง |
| `prereg.md` | สมมติฐานที่ล็อกไว้ |
| `QUESTIONS.md` | การตัดสินใจทั้งหมดที่โค้ดทำแทนคุณ และเรื่องที่ต้องตรวจ |
| `config\experiment.yaml` | ค่าตั้งของงานวิจัยและโมเดล AI |
| `runs\ledger.csv` | บันทึกทุกการรัน (ห้ามแก้ห้ามลบ) |
| `runs\<run_id>\metrics.json` | ตัวเลขผลทั้งหมดของแต่ละ run (แอปอ่านจากไฟล์นี้) |
| `reports\coverage_report.html` | รายงานความครบของข้อมูล |
| `runs\mining\<session>\candidates.csv` | ทุกสูตรที่ AI หรือคุณลอง พร้อมผล G5 |
