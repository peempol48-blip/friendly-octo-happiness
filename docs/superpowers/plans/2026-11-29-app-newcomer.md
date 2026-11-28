# App for newcomers (answer first) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Factor Lab Streamlit app readable by someone who does not know factor investing: a "เริ่มที่นี่" tab that answers first, plain tab names, and expert tables folded away.

**Architecture:** Keep one script with `st.tabs` (the render test needs every table in one run). New plain-language text and the headline numbers live in `src/app_text.py` / `src/app_model.py` with metrics.json paths per cell, so tests check them like the existing tables. `app.py` only arranges elements.

**Tech Stack:** Python 3.12, Streamlit 1.67 (`st.metric`, `st.container(horizontal=True, border=True)`, `st.expander`, `st.bar_chart`, `st.line_chart`), pandas, pytest + `streamlit.testing.v1.AppTest`.

**Spec:** `docs/superpowers/specs/2026-11-29-app-newcomer-design.md`

## Global Constraints

- The app reads only: no computation, no network, no key (CLAUDE.md §13.2). No remote fonts (Google Fonts is a network call): theme font stays `sans-serif`.
- Banner strings stay verbatim and visible above the tabs: `BANNER_COVERAGE`, `BANNER_HANDTRACE`; MOCK labels `MOCK AGENT` / `MOCK MINER` stay in `st.error`.
- Every number on screen comes from pipeline files; new numbers go through a `Table` with a metrics.json path per numeric cell.
- Plain-language sentences contain no digits and claim no more than the gate result.
- Existing tests are not edited or loosened (CLAUDE.md §3.6). New tests only.
- No custom CSS/HTML; no `use_container_width`; every chart/dataframe gets `alt=`.
- Commit as `[app] <task>`; stage only the files of the task (leave `.env.example`, `human_checks.yaml`, `runs/` alone). Do not push.
- Run `uv run ruff check . && uv run pytest -q` before each commit.

## Review Focus

- `gates.json` missing (gates not run) → every card shows "ยังไม่ได้ตัดสิน…" instead of crashing. Test in Task 1.
- A metrics.json without `market_only` (or any listed method) → headline skips that row. Test in Task 1.
- Members with no score (left-merge NaN in `in_mom_sleeve` / `in_lv_sleeve`) → NaN must not become `True` in "หุ้นที่ถูกซื้อ". Test in Task 1 (`bought_members`).
- Fixture source → home tab still renders, FIXTURE info visible, headline numbers from fixture metrics. Test in Task 2.
- Narrow window → horizontal card rows wrap without clipping. Browser check in Task 4.

---

### Task 1: Plain-language model layer

**Files:**
- Modify: `src/app_text.py` (verdicts, new constants, column specs, MINING_TAB, source_rows tab names)
- Modify: `src/app_model.py` (new `headline_table`, `bought_members`, `BOUGHT_COLUMNS`, re-exports)
- Test: `tests/test_app_explain.py` (new tests only), `tests/test_app_numbers.py` (new tests only)

**Interfaces:**
- Produces: each dict from `verdicts(...)` gains `"plain_q": str` and `"plain_a": str`.
- Produces: `PLAIN_METHOD: dict[str, str]` = `{"static": "ผสม 50/50", "market_only": "ปรับตามสภาพตลาด", "factor_only": "เอียงไปทางกฎที่แรงกว่า", "both": "ผสมสองแบบข้างบน"}`.
- Produces: `headline_table(m: dict) -> Table` with key `"headline"`, index column `"portfolio"`, numeric columns `"CAGR"`, `"max drawdown"`, `"Sharpe (ann.)"`, text column `"basis"`. Rows, in order, skipping any whose source is absent:
  - `PLAIN_METHOD["static"]` → `methods.static.net.{cagr,max_dd,sharpe_ann}`, basis "หลังหักค่าซื้อขาย"
  - `PLAIN_METHOD["market_only"]` → `methods.market_only.net.*`, basis "หลังหักค่าซื้อขาย"
  - `"ซื้อหุ้นทุกตัวเท่ากัน"` → `benchmarks.ew.gross.*`, basis "ก่อนหักค่าซื้อขาย"
  - `"SPY (กองทุนดัชนี)"` → `benchmarks.spy.*`, basis "ราคาจริงของกองทุน รวมปันผล"
- Produces: `BOUGHT_COLUMNS = ["id", "mom", "mom_pct", "in_mom_sleeve", "lv", "lv_pct", "in_lv_sleeve"]` and `bought_members(members: pd.DataFrame) -> pd.DataFrame` returning rows where either sleeve flag is truly `True` (NaN counts as not bought), columns `BOUGHT_COLUMNS`, flags as `bool`, index reset.
- Produces: `MINING_TAB = "AI หาสูตรใหม่"`; `column_spec("portfolio")`, `column_spec("basis")` return Thai label + Thai help.

- [ ] **Step 1: Write the failing tests**

In `tests/test_app_explain.py` add `test_verdicts_have_plain_question_and_answer_without_digits(runs, fx_cfg)`:
for gates given and `gates=None`, every verdict has non-empty `plain_q`/`plain_a`, `THAI.search` matches both, `re.search(r"\d", plain_q + plain_a) is None`; with `gates=None` every key except G0 has `"ยังไม่ได้ตัดสิน"` in `plain_a`; with gates, `plain_a` of a passing gate differs from a failing one (compare G0 pass text with a G1 fail text when ok differs).

In `tests/test_app_numbers.py` add:
- `test_headline_cells_equal_metrics_json(app_root)`: for train and validation metrics, `_check_table(headline_table(m), m) == 12`; every column of the table has `column_spec` label and Thai help.
- `test_headline_skips_missing_method(app_root)`: deep-copy validation metrics, delete `methods["market_only"]`, `len(headline_table(m).df) == 3` and the static row is first.
- `test_bought_members_treats_nan_as_not_bought()`: a frame with rows `in_mom_sleeve` / `in_lv_sleeve` = (True, NaN), (NaN, NaN), (False, True), (NaN, False) plus the other `BOUGHT_COLUMNS` → result ids are rows 0 and 2 only, flag dtypes are `bool`.

- [ ] **Step 2: Run to see them fail**

Run: `uv run pytest tests/test_app_explain.py tests/test_app_numbers.py -q -k "plain or headline or bought"`
Expected: FAIL on missing `plain_q` key / ImportError for `headline_table`, `bought_members` — then stub the three names returning wrong values and re-run until each test fails on an assertion, not an import.

- [ ] **Step 3: Implement**

Plain text per key (exact copy, owned here):
| key | plain_q | pass | fail |
| --- | --- | --- | --- |
| G0 | ตัวเลขในระบบเชื่อถือได้ไหม? | ได้ — โปรแกรมตรวจบัญชีพอร์ตทุกวัน รันซ้ำได้ผลเดิม และไม่แตะข้อมูลที่ปิดผนึกไว้ | ไม่ได้ — การตรวจความถูกต้องไม่ผ่าน อย่าใช้ตัวเลขของรอบนี้ |
| G1_mom | เลือกหุ้นที่ราคาขึ้นแรง (Momentum) ได้ผลไหม? | ได้ผล — หุ้นคะแนนสูงทำผลงานดีกว่าหุ้นคะแนนต่ำอย่างสม่ำเสมอ | ยังไม่เห็นผลชัด — หุ้นคะแนนสูงไม่ได้ทำผลงานดีกว่าหุ้นคะแนนต่ำอย่างสม่ำเสมอ |
| G1_lv | เลือกหุ้นที่ราคาแกว่งน้อย (Low Vol) ได้ผลไหม? | (same as G1_mom) | (same as G1_mom) |
| G3a | หุ้นที่ราคาขึ้นแรงทำผลงานต่างกันตอนตลาดขาขึ้นกับขาลงไหม? | ต่างกันจริง — ความต่างมากเกินกว่าจะเป็นแค่โชค | ยังสรุปไม่ได้ — ความต่างที่เห็นอาจเป็นแค่โชค หรือช่วงตลาดขาลงยังมีน้อยเกินไป |
| G3b | ปรับสัดส่วนเงินตามสภาพตลาด ดีกว่าแบ่งครึ่งตายตัวไหม? | ดีกว่า — มีวิธีที่ชนะการแบ่งครึ่งหลังหักค่าซื้อขาย ทั้งช่วงพัฒนาและช่วงยืนยัน | ยังไม่ดีกว่าอย่างชัดเจน — ยังไม่มีวิธีไหนชนะการแบ่งครึ่งแบบที่แยกจากโชคได้ ทั้งช่วงพัฒนาและช่วงยืนยัน |
| G4 | กฎที่ AI เสนอช่วยให้ดีขึ้นไหม? | ช่วย — ดีขึ้นแบบที่แยกจากโชคได้ และผู้ตรวจไม่คัดค้าน | ยังไม่ช่วยอย่างชัดเจน — ยังไม่ผ่านเกณฑ์ที่ประกาศไว้ล่วงหน้า |

`ok is None` → `plain_a = "ยังไม่ได้ตัดสิน — ยังไม่ได้รันขั้นตัดสินผล"`; G4 with no experiment → `"ยังไม่ได้ตัดสิน — ยังไม่มีการทดลองของ AI"`.
`headline_table` uses `build_table` with `text_cols={"basis": …}` after filtering rows whose `lookup` raises. Column specs: `"portfolio"` → ("พอร์ต", "text", plain help), `"basis"` → ("คิดค่าซื้อขายไหม", "text", help on net vs gross).
`source_rows`: replace "แท็บ 1–3" / "แท็บ 4" with the new tab names; keep the words "Agent" and "Holdout" in their `part` strings.

- [ ] **Step 4: Run tests**

Run: `uv run ruff check . && uv run pytest tests/test_app_explain.py tests/test_app_numbers.py tests/test_app_mining.py -q`
Expected: all pass (old ones untouched).

- [ ] **Step 5: Commit**

`git add src/app_text.py src/app_model.py tests/test_app_explain.py tests/test_app_numbers.py && git commit -m "[app] plain-language verdicts, headline table, bought members"`

### Task 2: Home tab "เริ่มที่นี่", tab names, banners, sidebar

**Files:**
- Modify: `app.py` (header block, sidebar, tab list, first tab)
- Test: `tests/test_app_numbers.py` (new test only)

**Interfaces:**
- Consumes: `verdicts(...)[i]["plain_q"|"plain_a"|"ok"|"evidence"]`, `headline_table(m)`, `PLAIN_METHOD`, `fmt_value`.
- Produces: tab labels in this order: `เริ่มที่นี่`, `ดูทีละเดือน`, `กฎเลือกหุ้นได้ผลไหม`, `ปรับตามตลาดช่วยไหม`, `AI ลองเปลี่ยนกฎ`, `MINING_TAB`, (`Holdout` if opened), `คำศัพท์`. Expert expander label constant in `app.py`: `DETAIL = "ดูตัวเลขละเอียด (สำหรับผู้เชี่ยวชาญ)"`.

- [ ] **Step 1: Write the failing test**

`test_home_tab_answers_first(app_root, monkeypatch)` (same env setup as the existing render test): `at.tabs[0].label == "เริ่มที่นี่"`; labels list equals the order above (fixture has no holdout); every `plain_a` from `verdicts(train, validation, gates, g4, cfg, variant)` appears in the joined `at.markdown` values; for each row of `headline_table(validation_metrics).df`, `fmt_value("pct", row["CAGR"])` is among `[x.value for x in at.metric]`; `BANNER_HANDTRACE` still in warnings; no exception.

- [ ] **Step 2: Run to see it fail**

Run: `uv run pytest tests/test_app_numbers.py -q -k home_tab`
Expected: FAIL on the first tab label (`ภาพรวม`).

- [ ] **Step 3: Implement in `app.py`**

- Header above tabs: title, one plain sentence of what is tested, data-source line, banners as `st.warning(f"{BANNER} — <one plain sentence what it means>", title="ข้อควรรู้")`.
- Sidebar: labels "ข้อมูลที่ใช้" / "ช่วงเวลาที่ดู"; period options formatted with years from `cfg.periods.validation` / `cfg.periods.train` (load `cfg` before the sidebar), e.g. "ช่วงยืนยันผล 2011–2018 (validation)".
- `เริ่มที่นี่`: (1) subheader "คำตอบสั้น ๆ" + `st.container(horizontal=True)` of bordered cards for G0, G1_mom, G1_lv, G3a, G3b — each card: badge, `plain_q` bold, `plain_a`, an `st.expander("หลักฐานเป็นตัวเลข")` with the existing `evidence`; (2) subheader "ถ้าลงทุนตามแต่ละวิธี เงินโตปีละเท่าไร" + one `st.metric` per headline row (label = portfolio, value = `fmt_value("pct", CAGR)`, help = basis + max drawdown + Sharpe via `fmt_value`) + `st.line_chart` of `portfolio_nav` (cost 7, haircut base) for methods in `PLAIN_METHOD` only, columns renamed with `PLAIN_METHOD`; (3) "ระบบทำงานอย่างไร" — 4 bordered step cards with Material icons; (4) "อยากรู้ต่อ ดูแท็บไหน" — question → tab name list; (5) "ข้อควรระวัง" (existing list) and the real-vs-simulated table inside an expander; existing "ขั้นตอนการทำงาน" expander kept.

- [ ] **Step 4: Run tests**

Run: `uv run ruff check . && uv run pytest tests/test_app_numbers.py tests/test_app_mining.py tests/test_app_explain.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

`git add app.py tests/test_app_numbers.py && git commit -m "[app] answer-first home tab and plain tab names"`

### Task 3: Detail tabs answer first, tables folded; theme

**Files:**
- Modify: `app.py` (tabs ดูทีละเดือน … AI หาสูตรใหม่)
- Create: `.streamlit/config.toml`
- Test: `tests/test_app_numbers.py` (new test only)

**Interfaces:**
- Consumes: `bought_members`, `BOUGHT_COLUMNS`, `factor_tables(m)[1]` (key `quintiles`), `DETAIL`.

- [ ] **Step 1: Write the failing test**

`test_detail_tables_are_folded_under_expert_expanders(app_root, monkeypatch)`: run the app as above; count of `at.expander` with label `DETAIL` ≥ 4; the existing render test still finds every model table (run it unchanged in Step 4).

- [ ] **Step 2: Run to see it fail**

Run: `uv run pytest tests/test_app_numbers.py -q -k folded` → FAIL (0 expanders with that label).

- [ ] **Step 3: Implement**

- ดูทีละเดือน: plain question line; selectbox; one-line summary (market state in `STATE_DESC`, members / scored / bought counts); dataframe `bought_members(members)` titled "หุ้นที่ถูกซื้อเดือนนี้"; full member table and the single-stock trace inside `DETAIL`.
- กฎเลือกหุ้นได้ผลไหม: plain cards for G1_mom, G1_lv; `st.bar_chart` of the quintiles table melted to (กลุ่ม Q1..Q5, ผลตอบแทนเฉลี่ยต่อเดือน, สัญญาณ), `stack=False`, caption "ถ้ากฎดี แท่งควรสูงขึ้นจากซ้ายไปขวา"; existing how-to-read, tables, IC chart, RS63 table and literature expander inside `DETAIL`.
- ปรับตามตลาดช่วยไหม: plain cards G3a, G3b; NAV chart first; how-to-read, NOT_INVESTABLE caption, all method tables and gate explain inside `DETAIL`.
- AI ลองเปลี่ยนกฎ: plain card G4; MOCK error stays above; the rest inside `DETAIL`.
- AI หาสูตรใหม่: keep the "ผ่าน G5" markdown line and MOCK MINER error on top; metrics row; tables, chart and Alphalens images inside `DETAIL`.
- `.streamlit/config.toml`: `[theme] base = "light"`, calm blue `primaryColor`, `font = "sans-serif"`, `baseRadius = "8px"`, an 8-color `chartCategoricalColors`; nothing else.

- [ ] **Step 4: Run the full suite**

Run: `uv run ruff check . && uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

`git add app.py .streamlit/config.toml tests/test_app_numbers.py && git commit -m "[app] detail tabs answer first, expert tables folded, theme"`

### Task 4: Verify in the browser

- [ ] Reload http://localhost:8502/ (real data); read the page text of every tab; check console for errors.
- [ ] Switch the source to ข้อมูลจำลอง and back; switch period train/validation.
- [ ] `resize_window` to mobile and confirm the card rows wrap; reset to desktop.
- [ ] Screenshot the home tab for the user.
