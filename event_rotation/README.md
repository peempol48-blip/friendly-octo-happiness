# Event Rotation V3

**คำถามวิจัย** หลังข่าวกระทบบริษัทหนึ่ง หุ้นที่เกี่ยวข้องยังมีผลตอบแทนส่วนเกินเหลืออยู่หลังเข้าซื้อได้จริงหรือไม่

โปรเจกต์วิจัยรายวันสำหรับหุ้นใน S&P 500 ใช้เหตุการณ์และความสัมพันธ์ที่มีหลักฐาน ณ เวลานั้น เทียบกับ SPY และโมเดลพื้นฐาน มีพอร์ตกระดาษเท่านั้น ไม่มีการส่งคำสั่งซื้อขาย

## เริ่มใน 1 นาที

- เปิด [รายงาน HTML](dist/Event_Rotation_V3.html) ในชุด ZIP ได้ทันที เลือกตัวอย่างในรายการเพื่อดูว่าเกิดอะไรขึ้นก่อนและหลังซื้อ รายงานนี้มีข้อมูลจำลองเท่านั้น
- บน Windows ที่ติดตั้ง uv แล้ว ดับเบิลคลิก **start_demo.bat** เพื่อสร้างผลใหม่และเปิด Dashboard ครั้งแรกบนเครื่องใหม่อาจต้องใช้อินเทอร์เน็ตเพื่อติดตั้ง Python 3.11 และแพ็กเกจตาม lockfile
- ถ้ามีผลจำลองอยู่แล้ว ใช้คำสั่ง Streamlit ด้านล่างได้เลย เปิดเฉพาะเครื่องตัวเอง หยุดด้วย Ctrl+C
- เปิด Terminal ในโฟลเดอร์ event_rotation ซึ่งมี pyproject.toml ของตัวเอง ไม่ต้องเปิดชุดทดสอบที่กันไว้ใน Factor Research

~~~powershell
uv sync --locked --extra dev
uv run --locked --extra dev rotation run --config configs/fixture.yaml --mode fixture
uv run --locked --extra dev streamlit run dashboard/app.py
~~~

ตรวจทุกขั้นในครั้งเดียว รวม pytest, Ruff, HTML และตรวจสถานะข้อมูลจริงโดยไม่เปิดการทดสอบจริง

~~~powershell
uv run --locked --extra dev python scripts/verify.py
~~~

## อ่านผลอย่างไร

1. **Event explorer** เลือก Cluster, Security และระยะถือ 1/3/5 วัน ดูหลักฐานที่ระบบรู้ในตอนนั้น แล้วเทียบกับผลที่เกิดขึ้นภายหลัง
2. **Rotation** อ่าน CAR เทียบกับสิ่งที่คาดตามตลาด ความแข็งแรงสัมพัทธ์และปริมาณซื้อขายบอกการเคลื่อนไหวร่วมกัน ข้อมูลนี้ระบุไม่ได้ว่าเงินจากหุ้น A ถูกนำไปซื้อหุ้น B จริง
3. **Portfolio** เทียบ M6 กับ M2 แล้วเพิ่ม MatchedM2 เพื่อควบคุมสัดส่วนเงินสด M6Rank ใช้คะแนนจัดอันดับแบบไม่มีตัวกรองการตัดสินใจ ใช้เพื่อวินิจฉัยเท่านั้น
4. **Validation** ดูจำนวนกลุ่มที่ใช้คำนวณ ช่วงความไม่แน่นอน และสัดส่วนการงดตัดสินใจ อ่านผลทุกโมเดลได้ใน validation.json

| คำ | ความหมาย |
|---|---|
| Candidate | ผ่านทั้งเงื่อนไขความน่าจะเป็น ค่าคาดหวังสุทธิและขอบล่างของค่าเฉลี่ย ยังต้องตรวจเพดานรายหุ้นและกลุ่มอุตสาหกรรม |
| Wait | มีข้อมูลอ้างอิงแต่ผลคาดหมายหรือความมั่นใจยังต่ำ |
| Abstain | หลักฐานยังไม่เพียงพอ ข้อมูลขาด หรือเป็นข่าวที่โมเดลไม่คุ้นเคย |
| Missed reaction | ราคาปิดครั้งสุดท้ายก่อนเหตุการณ์ถึงราคาเปิดที่โมเดลใช้เข้าซื้อ |
| Remaining | ผลตอบแทนรวมจากราคาเปิดเข้าไปถึงราคาเปิดออก การชนะ SPY หลังต้นทุนต้องดูค่า net เพิ่มด้วย |
| Opportunity decay | ผลตอบแทนแบบเข้าเร็วลบผลตอบแทนแบบเข้าตามรอบหลัก ใช้จุดออกเดียวกัน ติดลบได้ |

ตัวอย่างเวลา New York ในวันทำการปกติ หากระบบได้รับข่าวจันทร์ 17.00 น. จะตัดสินใจอังคาร 16.15 น. ซื้อที่ราคาเปิดวันพุธ และขายที่ราคาเปิดวันพฤหัสเมื่อถือ 1 วัน ข้อมูลรายวันแยกการเคลื่อนไหวก่อนและหลังข่าวระหว่างวันได้ไม่หมด

## Research mode

Read [V3](V3.md), [input contract](DATA_ONBOARDING.md) and [build results](BUILD_STATUS.md). The ZIP includes column templates, no real market data. Event detection starts with structured events and dated evidence. A raw news feed alone is insufficient. The simulation includes deliberately planted effects. Do not use fixture performance as evidence.

~~~powershell
uv run --locked --extra dev rotation audit --config configs/research.yaml --mode research
~~~

Exit 3 means missing or rejected inputs. The audit report identifies the files and schema. Only after the audit passes and the specification is frozen, run the following command once. It seals artifacts/research/holdout.json before model evaluation. A failed run retains the seal and pending folder for investigation.

~~~powershell
uv run --locked --extra dev rotation run --config configs/research.yaml --mode research
~~~

## Architecture

| Code | Responsibility |
|---|---|
| config, clock, data, fixture | Typed settings, XNYS dates, source audit, deterministic synthetic history |
| market, study, replay | Dated graph, market model, event windows, split/dividend accounting, executable labels |
| knowledge, models | Historical retrieval, conditional models, blocked validation, calibration and abstention |
| portfolio | One book per strategy, cost scenarios, paired block bootstrap |
| cli | Immutable run directories, checksums and LATEST pointer |
| dashboard, scripts | Local Streamlit viewer, test harness, structured imports and portable fixture report |

Source is in src/rotation. Generated tables are in artifacts/{mode}/{run_id}. The latest complete run is named in LATEST. Normalized tables are under data/normalized. A stage request verifies the preceding manifest then recomputes the full fixture workflow to keep dependencies consistent. Run scripts/preview.py after a fixture run, then scripts/package_release.py to create a portable ZIP. It excludes raw data, research outputs and environments.

This directory can be used on its own. The included CI workflow takes effect when it is the root of a GitHub repository. It has not been published.
