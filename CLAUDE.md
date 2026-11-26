# CLAUDE.md — S&P 500 Factor Lab (v3, submission-first)

You are building a stock-level factor research lab on S&P 500 constituents.
The **submission build** (M0–M5) must be finishable in about two working days.
Extensions (E1–E4) start only when the human says so.

---

## 1. Precedence

1. **§2 Locked research spec** controls research questions, formulas and thresholds. It mirrors the human's Master Spec.
   - If `docs/MASTER_SPEC.md` exists and disagrees with §2, STOP and ask. Never pick silently.
2. **The rest of this file** controls how you write code.
3. **Ambiguity** → choose the option least likely to flatter results, log it in `QUESTIONS.md`, and continue. STOP only if a §2 item would change.

---

## 2. Locked research spec

Items marked **CONFIRM** are checked by the human at the M0 STOP. After git tag `prereg-v1`, nothing here changes without a new tag that the human approves.

### 2.1 Questions

- **RQ1.** Do Momentum and Low Volatility rank S&P 500 stocks usefully? Measured by Rank IC and Q5−Q1.
- **RQ2.** Does factor performance differ by market state?
  - **Primary contrast:** Momentum Q5−Q1 in Down trend vs Up trend (Daniel–Moskowitz 2016).
  - Every other contrast is exploratory and is labelled so.
- **RQ3.** Does state-based weighting beat fixed weighting after costs?
  - Each dynamic method is compared against **both** Static 0.50 **and** Static-matched (§2.6).

### 2.2 Data, universe, periods

- **Universe:** point-in-time S&P 500 members, from 2001-01-01. There is no fixed-cohort mode.
- **Periods:**
  - warmup: 1999-01-01 to 2000-12-31
  - train: 2001-01-01 to 2010-12-31
  - validation: 2011-01-01 to 2018-12-31
  - holdout: 2019-01-01 to snapshot end (opened once, by the human)
- **Rebalance date T:** last trading day of each month.
  - Signals use data up to the close of T.
  - Trades happen at the open of T+1.

### 2.3 Signals

- **MOM** = P[T−21] / P[T−252] − 1.
  - Needs ≥ 220 valid daily returns in the 252 days ending at T.
  - Source: Jegadeesh–Titman 1993.
- **LV** = −std(daily returns over the 63 days ending at T, ddof=1).
  - Needs ≥ 55 valid returns.
  - Source: Blitz & van Vliet 2007, "The Volatility Effect". Betting Against Beta (Frazzini–Pedersen 2014) is a related mechanism but studies beta, not volatility. The 63-day window is this project's own choice.
- **Eligibility:** a factor is skipped at T if fewer than 100 names are eligible. Its weight then moves to the other sleeve.
- **Rank:** percentile rank within eligible names at T, average ties.
- **Quintiles:** ordinal rank r = 1..N (ties broken by id ascending), q = floor((r−1)·5/N)+1. Q5 is the top.

### 2.4 Sleeves and benchmarks

- **Sleeve:** for each factor, Q5 names equally weighted at the T+1 open, then buy-and-hold (weights drift) until the next T+1 open.
- **Benchmarks:**
  - EW universe (primary): eligible members, equally weighted, same schedule.
  - SPY total return (reference).

### 2.5 States

**Market state at close T**
- Trend: Up if ^GSPC(T) > SMA200(T), where SMA200 includes T.
- vol21 = std(log returns over 21 days) × √252.
- Stress if the percentile of vol21(T) among vol21 over the **756 trading days before T** (T excluded) is ≥ 80.
- Four states: up_calm, up_stress, down_calm, down_stress.
- episode_id increments whenever the state changes between consecutive T.

**Factor strength, relative (CONFIRM)**
- Active63_f = 63-day sleeve return − 63-day EW benchmark return.
- RS63 = Active63_MOM − Active63_LV.
- RS63 > 0 means Momentum is stronger; RS63 < 0 means Low Vol is stronger; undefined if either sleeve lacks 63 days of history.

**Relative downside — explanation only, never used for weights**
- a_t = sleeve daily return − EW benchmark daily return.
- ActiveDD21 = sqrt(mean(min(a_t, 0)²) over 21 days) × √252.
- Shown in the app with its percentile against the sleeve's own history.

### 2.6 Methods

w_MOM is the Momentum sleeve weight; the Low Vol sleeve gets 1 − w_MOM.

| Method | w_MOM |
| --- | --- |
| static | 0.50 |
| market_only (CONFIRM) | up_calm 0.50 · up_stress 0.50 · down_calm 0.40 · down_stress 0.25 |
| factor_only (CONFIRM) | RS63 > 0 → 0.65 · RS63 < 0 → 0.35 · zero or undefined → 0.50 |
| both | mean(market_only, factor_only) |
| static_matched_<m> | constant = time-average of w_MOM for method m over the evaluated period |

- **Static-matched** is an attribution benchmark, not an investable strategy, because it uses the full-period average. Label it that way everywhere.
- **Stock weight:** w_i = w_MOM·w_i^MOM + (1−w_MOM)·w_i^LV. Overlapping names add up.

### 2.7 Execution

- Cost: 7 bps per side on traded notional. Sensitivity at 10 and 20 bps, plus a break-even cost.
- Cash earns DTB3.
- No leverage, no shorts.

### 2.8 Gates (code decides)

- t-stat thresholds: t ≥ 2.0 for known factors; t ≥ 3.0 for any new signal.
- Timing claims: p < 0.10 for timing value and the agent variant.
- Primary state contrast: p < 0.05, with ≥ 24 months and ≥ 3 episodes in each state.
- DSR ≥ 0.95, with N = all ledger trials in that period.
- The French momentum correlation is a **diagnostic only**. Report it; never gate on it.

### 2.9 Literature mapping

`docs/literature_mapping.md` holds the Shu & Mulvey (2024) 17-feature table: 13 factor features computed on active returns, 4 market features.
- The human supplies it from the Master Spec. Do not write it from memory.
- The app shows only variables the system actually computes.

---

## 3. Hard rules

1. **No look-ahead.** Every value used at T comes through `PITView(as_of=T)`. Never filter or rank at T using information dated after T.
2. **Holdout sealed.**
   - `build` writes data from 2019 on to `holdout/panel_holdout.parquet` and records only its hash and row count.
   - Nothing else computes, prints or reports from those dates. That includes the coverage report, which is limited to dates ≤ 2018-12-31.
   - Only `run_lab.py holdout` (human, §13) may load them.
3. **Every real-data backtest is a trial.**
   - The engine appends to `runs/ledger.csv` on every run that touches train or validation, including failed runs and debugging runs.
   - Never edit or delete ledger rows. Debug with `--fixture`.
4. **Code decides, LLMs propose.**
   - Gates come only from `src/gates.py` reading `metrics.json`.
   - The reviewer LLM can only veto.
5. **No invented numbers.** Every number in the app, memos, README or your chat comes from pipeline output files.
6. **Never weaken a test** to make it pass. If you think a test is wrong, explain in `QUESTIONS.md`.
7. **Human checkpoints are the human's.**
   - Never edit values in `human_checks.yaml`.
   - Never create tags `prereg-v1` or `holdout-ready`.
8. **Secrets.**
   - `ANTHROPIC_API_KEY` comes from the environment only.
   - Never open, print or commit `.env`.
   - The app needs no key.
9. **Determinism.** Same snapshot + config + seed ⇒ identical outputs, verified by hash.

---

## 4. Human checkpoints

You create `human_checks.yaml` once. After that, only the human edits it.

```yaml
prereg_approved: false        # M0: CONFIRM items in §2 checked against the Master Spec
ticker_map_confirmed: false   # M1: data/ticker_map_candidates.csv reviewed
coverage_accepted: false      # M1: coverage report read; limitations accepted
hand_trace_verified: false    # M2: 3 stocks recomputed by hand (non-blocking)
agent_real_allowed: false     # M4: allow a real LLM call (otherwise MockAgent)
```

Real-data `backtest`, `gates` and `agent` refuse to run unless all three hold:
- `prereg_approved: true`
- `ticker_map_confirmed: true`
- `coverage_accepted: true`

…and the git tag `prereg-v1` exists.

While `hand_trace_verified: false`, the app shows the banner "สูตรยังไม่ได้ตรวจด้วยมือ".

**STOP** after M0, M1 and M5. When you stop, end your turn with one short message saying exactly what the human must do.

---

## 5. Session protocol

1. Read `PROGRESS.md` (create it from §17 if missing) and `QUESTIONS.md`.
2. Take the first unticked task.
3. Write tests first, on the offline fixture. Then implement.
4. Run `uv run ruff check . && uv run pytest -q` until green.
5. Tick the task with the date and a one-line note. Commit as `[M<n>] <task>`. Do not push.
6. At a STOP, stop.

---

## 6. Stack

- **Python and environment:** Python 3.12 with `uv` (commit `uv.lock`).
- **Runtime libraries:** pandas>=2.2, numpy, scipy, statsmodels, pyarrow, pyyaml, pydantic>=2, typer, requests, yfinance, python-dotenv, anthropic, jsonschema, streamlit, plotly.
- **Dev libraries:** pytest, ruff.
- **Data shapes:** prices are wide float64 DataFrames (rows are tz-naive trading dates, columns are security ids). Outputs are long Parquet sorted by (date, id).
- **Randomness:** `numpy.random.default_rng(seed + k)` only.
- **Units:** returns are decimals; percentiles are 0–100.

---

## 7. Repo layout

```
CLAUDE.md  PROGRESS.md  QUESTIONS.md  README.md  prereg.md  holdout_plan.md  human_checks.yaml
config/experiment.yaml  config/fixture.yaml
docs/MASTER_SPEC.md (human)  docs/literature_mapping.md (human)  docs/metrics_schema.md
schemas/proposal.schema.json  schemas/metrics.schema.json
.claude/settings.json  .env.example  .gitignore
data/snapshots/<id>/raw/, manifest.json
data/processed/panel_dev.parquet, universe.parquet, calendar.parquet
data/ticker_map_candidates.csv, ticker_map.csv, overrides.csv, data_quality.csv, README_data.md
src/config.py manifest.py ledger.py checkpoints.py pit.py
src/data/fetch.py snapshot.py build_panel.py coverage.py
src/states.py signals.py sleeves.py weights.py execution.py
src/eval/univariate.py robust.py metrics.py
src/gates.py
src/agent/registry.py report.py llm.py runner.py memo.py check_memo.py reviewer.py
src/holdout.py
run_lab.py  app.py
reports/coverage_report.html, hand_trace/
runs/ledger.csv, runs/<run_id>/   runs_fixture/
holdout/panel_holdout.parquet, report/, .lock
tests/fixtures/make_synthetic.py, tests/test_*.py
```

**`.gitignore`:** `.env`, `data/snapshots/`, `data/processed/`, `holdout/*.parquet`, `runs/**/*.parquet`, `runs_fixture/`, `.venv/`.

**`.claude/settings.json`** (defense in depth only; the code guards in §13 are what actually protect):

```json
{"permissions":{"deny":["Read(./.env)","Read(./.env.*)","Edit(./.env)","Read(./holdout/**)",
"Bash(cat .env)","Bash(uv run python run_lab.py holdout:*)","Bash(python run_lab.py holdout:*)",
"Bash(git tag prereg-v1:*)","Bash(git tag holdout-ready:*)","Bash(git push:*)"]}}
```

---

## 8. Config (`config/experiment.yaml`)

```yaml
version: 3
seed: 20261127
data:
  snapshot_id: null
  constituents_repo: fja05680/sp500
  price_start: 1999-01-01
  index_start: 1990-01-01
  yfinance: {auto_adjust: false, repair: false, batch_size: 50, sleep_s: 2.0, max_retries: 5}
  coverage_warn: 0.90
  delist_haircut: {base: 0.0, stress: -0.30}
  ticker_reuse_gap_days: 30
  end_of_data_pending_days: 10
universe: {start: 2001-01-01, min_eligible: 100}
periods:
  warmup: [1999-01-01, 2000-12-31]
  train: [2001-01-01, 2010-12-31]
  validation: [2011-01-01, 2018-12-31]
  holdout: [2019-01-01, snapshot_end]
factors:
  momentum: {lookback: 252, skip: 21, min_obs: 220}
  low_vol: {window: 63, min_obs: 55}
market_state: {trend_sma: 200, vol_window: 21, stress_lookback: 756, stress_pct: 80}
factor_strength: {active_window: 63}
active_downside: {window: 21, history_min_days: 252}
weights_mom:
  static: 0.50
  market_only: {up_calm: 0.50, up_stress: 0.50, down_calm: 0.40, down_stress: 0.25}   # CONFIRM
  factor_only: {mom_stronger: 0.65, lv_stronger: 0.35, neutral: 0.50}               # CONFIRM
  both: mean
  static_matched: true
execution: {rebalance: month_end, cash_rate: DTB3}
costs_bps: {base: 7, sensitivity: [10, 20], break_even: {lo: 0, hi: 500, tol: 0.5}}
evaluation:
  nw_lag: 3
  bootstrap: {block_months: 6, n: 10000}
  subperiods:
    train: [[2001-01-01, 2005-12-31], [2006-01-01, 2010-12-31]]
    validation: [[2011-01-01, 2014-12-31], [2015-01-01, 2018-12-31]]
gates: {t_known: 2.0, t_new: 3.0, p_timing: 0.10, p_state: 0.05, state_min_months: 24,
        state_min_episodes: 3, dsr_min: 0.95, accounting_tol: 1.0e-8, weight_sum_tol: 1.0e-9}
agent:
  provider: mock                 # becomes anthropic only if agent_real_allowed and a key exists
  model: claude-sonnet-5-5
  reviewer_model: claude-haiku-5-5
  max_usd_per_call: 1.00
  budget_per_session: 1          # submission demo: one experiment
  allowed_period: validation
  registry: {hold_buffer: [0.25, 0.30, 0.40]}
  demo_default: {type: hold_buffer, params: {buffer: 0.25}}
```

**Config rules**
- A pydantic model validates the file; unknown keys are an error.
- `config_hash` = sha256 of canonical JSON.
- `config/fixture.yaml` has the same schema with synthetic dates: warmup 2015, train 2016–2017, validation 2018–2019, holdout 2020–2021. It sets `min_eligible: 20`, `stress_lookback: 126`, bootstrap `n: 500`.

---

## 9. Data (M1)

### 9.1 Sources

**Constituents**
- List repo files via `https://api.github.com/repos/fja05680/sp500/contents`.
- Take the file whose name starts with `S&P 500 Historical Components & Changes`, preferring one containing `Updated`. Record its name and blob sha.
- Parser asserts 480–510 tickers per row from 2001 on.
- Write the quirks you find to `data/README_data.md`.

**Prices**
- Call `yfinance.download(..., auto_adjust=False, actions=True, repair=False, threads=False, group_by="ticker", progress=False)`. Always set `auto_adjust` explicitly.
- Download in batches, with backoff, cached per ticker so it can resume.
- Yahoo symbols replace `.` with `-`.
- Tickers with no data go to `data/missing_tickers.csv`.

**Index and ETF:** ^GSPC from 1990-01-01; SPY from 1999-01-01.

**DTB3:** `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3`. Treat `.` as NaN, forward-fill, divide by 100.

**Ken French (diagnostic only)**
- From `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/`, download `F-F_Momentum_Factor_CSV.zip`.
- Parse only the monthly YYYYMM block and divide by 100.

### 9.2 Snapshot

- Raw files go to `data/snapshots/<YYYYMMDD-hash8>/raw/`.
- `manifest.json` records per-file sha256, URL, UTC timestamp, package versions and `data_end`.
- Once `snapshot_id` is set, research commands never download again.

### 9.3 Panel rules

1. **Calendar:** ^GSPC trading days. T is the last trading day of the month; T+1 is the next trading day.
2. **Ticker map:**
   - Candidate rule: a removal of X and an addition of Y on the same day, where X has no Yahoo data. Write candidates to `ticker_map_candidates.csv`.
   - The human copies confirmed rows to `ticker_map.csv`. Unconfirmed tickers count as missing.
3. **Ticker reuse:** if Yahoo history starts more than `ticker_reuse_gap_days` after membership starts, the earlier member-days are missing. Never borrow another company's prices.
4. **Adjustment:**
   - adj = AdjClose/Close; adj_open = Open × adj; adj_close = AdjClose.
   - Returns come from adj series only. Raw Close × Volume is for display only.
5. **Quality flags** go to `data_quality.csv` and are never silently fixed:
   - price ≤ 0
   - |return| > 50% with no split
   - zero volume for more than 5 days

   Human overrides go in `overrides.csv` with a reason.
6. **Price status for each held name:**

   | Status | Condition | Treatment |
   | --- | --- | --- |
   | **gap** | missing days, then prices resume | Hold. Value at the last close. No trade. |
   | **terminated** | no price after day d, and d is more than `end_of_data_pending_days` before data_end | Exit on the first missing trading day at adj_close(d) × (1 + haircut). Cash stays until the next rebalance. |
   | **pending** | prices stop within `end_of_data_pending_days` of data_end | Keep at the last close, flag it, show separately. |

   Every result is produced under `haircut=base` (primary) and `haircut=stress`. Proceeds are never reinvested before the next rebalance.
7. **Coverage, two ratios per month** (both limited to ≤ 2018-12-31):
   - `priced_share` = members with a price at T / members.
   - `computable_share_f` = members eligible for factor f / members.

   Write them to `reports/coverage_report.html` and `.csv`, with the top missing names. If the yearly minimum of `priced_share` is below `coverage_warn`, every app page and the README carry the banner: "ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น".
8. **Split:**
   - `panel_dev.parquet` holds dates ≤ 2018-12-31.
   - `holdout/panel_holdout.parquet` holds dates ≥ 2019-01-01; record only its hash and row count.
   - `PITView.get(field, as_of)` raises `LookAheadError` past `as_of` and `HoldoutSealedError` for holdout dates unless `allow_holdout=True`.

---

## 10. Engine (M2)

S3 market state → S4 signals → S5 sleeves, benchmarks, RS63, ActiveDD21 → S6 weights → S7 execution. Formulas are in §2.

**S7 execution, per method × cost × haircut**
1. Value holdings at the adj_open of T+1.
   - A name with no open that day keeps its position, valued at the last close; it trades at its next available open.
2. Target notional = w_i × NAV_open. Trade the difference against current holdings. Fractional shares are allowed.
3. Cost = bps/1e4 × |notional|, taken from cash. If cash would go negative, scale buys down pro rata.
4. Cash accrues DTB3(t−1)/252 per trading day.
5. Daily identity: NAV = Σ shares × adj_close + cash, within `accounting_tol`. If it fails, stop the run.
6. Turnover per rebalance = ½ Σ|w_target − w_drifted|.
7. Monthly return = ratio of month-end NAVs. Excess return = minus DTB3/12.

**Agent variant `hold_buffer = b`**
- A sleeve keeps a current holding while that name stays in the top b of ranks.
- Free slots are then filled from the top 20% by score, up to the Q5 count.

**Outputs**
- `market_state.parquet`, `scores.parquet`, `sleeve_nav.parquet`, `bench_nav.parquet`
- `factor_strength.parquet` (Active63, RS63, ActiveDD21 and its percentile)
- `targets.parquet`, `fills.parquet`, `portfolio_nav.parquet`

**Ledger:** the engine writes ledger rows and `run_manifest.json` itself. This exists before the first real backtest, as part of M2.

---

## 11. Evaluation (M3)

Computed per period (train, validation) using `cost=7` and `haircut=base`; the other settings are sensitivity runs.

**Forward return**
- R_{i,T} = adj_open(T'+1) / adj_open(T+1) − 1, where T' is the next rebalance date.
- A name that terminates uses its exit value.

**Factor ranking metrics**
- IC_T = Spearman(signal, R) at each T. Report mean, Newey–West t (statsmodels OLS on a constant, HAC, lag 3) and ICIR = mean/std × √12.
- Q1–Q5 equal-weight mean of R; the Q5−Q1 series with its NW t; Q5 minus the EW benchmark.

**State table**
- Q5−Q1 for each factor by market state: mean, t, months, episodes.
- Flag "ข้อมูลไม่พอ" when a state has fewer than 24 months or fewer than 3 episodes.
- Primary contrast (Momentum, Down vs Up): paired circular block bootstrap, 6-month blocks, one-sided p.

**Methods (all methods plus the static_matched benchmarks)**
- Net and gross: CAGR, vol, Sharpe, max drawdown, turnover, cost drag.
- Quarterly returns.
- Quarters where Both did worse than Factor-only, i.e. where adding market information hurt.

**Timing value**
- Net Sharpe difference of each dynamic method vs static, and vs its static_matched.
- Paired block bootstrap with the same indices for both series; report one-sided p and a 90% CI.

**Costs:** results at 7, 10 and 20 bps; break-even cost by bisection.

**DSR** (Bailey & López de Prado 2014) on monthly Sharpe.
- N = ledger trials in the period; V = variance of Sharpe across those trials.
- γ₃ = skewness, γ₄ = Pearson kurtosis, T = number of months. If N = 1, SR* = 0.

```
SR* = sqrt(V)·[(1−0.5772)·Φ⁻¹(1−1/N) + 0.5772·Φ⁻¹(1−1/(N·e))]
DSR = Φ((SR−SR*)·sqrt(T−1) / sqrt(1 − γ₃·SR + (γ₄−1)/4·SR²))
```

**Diagnostics (reported, never gated)**
- Subperiod signs.
- Correlation of the Momentum Q5−Q1 series with French Mom. French Mom is six value-weighted size × prior-return portfolios, so a low value is expected and must be shown as is.

**Outputs**
- `runs/<run_id>/metrics.json`, validated by `schemas/metrics.schema.json` and documented in `docs/metrics_schema.md`.
- `state_table.csv`, `ic_series.parquet`, `quintile_returns.parquet`.

---

## 12. Gates (M3) and agent demo (M4)

| Gate | Pass when ALL hold |
| --- | --- |
| G0 integrity, every run | accounting within tol; determinism hash matches a re-run of the first 24 rebalances; targets sum to 1 within tol with no NaN; holdout untouched |
| G1 factor works, per factor | train: IC > 0 with NW t ≥ 2.0, and Q5−Q1 > 0 with NW t ≥ 2.0. Validation: IC > 0 |
| G3a state dependence | primary contrast p < 0.05, both states have ≥ 24 months and ≥ 3 episodes |
| G3b timing value, per dynamic method | train: beats static **and** static_matched with p < 0.10. Validation: both differences > 0. DSR ≥ 0.95 |
| G4 agent variant | validation: net Sharpe vs parent > 0 with p < 0.10; the sign holds in both validation halves; DSR ≥ 0.95; no reviewer veto |

- G0 failure: the run is marked invalid, hidden in the app, and still counted as a trial.
- A G1–G4 failure is a research result. Explain it in plain words.

**Agent demo: one experiment, one parent, one changed rule**

1. `report.py` builds the agent input from the train and validation metrics. It contains aggregated tables only: no tickers, no prices, no dates (episodes are labelled E01, E02, …), and no holdout data.
2. `llm.py` obtains a proposal. It calls the Anthropic SDK with no tools, JSON only, validated against `schemas/proposal.schema.json` with up to 2 retries.
   - It uses `MockAgent` when `agent_real_allowed` is false or no key is set. MockAgent returns `demo_default`.
   - The app shows "MOCK AGENT" on any mock result.
   - Required proposal fields: `parent_run_id`, `question`, `hypothesis`, `experiment {type, params}`, `period: "validation"`, `success_criterion: "G4"`.
3. `runner.py` rejects any proposal that is outside the registry, uses a period other than validation, is a duplicate, or exceeds the budget.
   - If accepted, it runs S3–S11 on validation and writes the ledger.
4. The memo uses placeholders only, e.g. `{{methods.static.net_sharpe}}`, which `memo.py` renders from `metrics.json`.
   - `check_memo.py` rejects unresolved placeholders and any stray numbers, except Q1–Q5, E\d+, G\d and the proposal's own parameter values.
   - The memo must state: the cost saved (bps per year), the gross return given up, and the net result.
5. `reviewer.py` may veto for one of three reasons: overclaim, cherry_pick, missing_caveat. It cannot pass a failed gate.

---

## 13. Holdout and app (M5)

### 13.1 `run_lab.py holdout --plan holdout_plan.md`

You implement this and test it on the fixture. You never run it on real data.

**Plan front matter:** `snapshot_id`, `holdout_end`, `configs` (a list of `{path, sha256}`: the baseline plus at most 1 variant), `expected_direction`, `success_criterion`, `approved_by_human: true`.

**It refuses unless all of these hold:**
- tag `holdout-ready` is at HEAD
- the working tree is clean
- the hashes match
- `holdout/.lock` is absent
- stdin is a TTY and the user types the first 8 hex characters of the plan's sha256

Tests bypass the TTY check only through monkeypatch.

**Output:**
- `holdout/report/`: metrics, quarterly returns, summary
- `holdout/.lock`
- ledger rows with `period=holdout`

Report the results whatever they are.

### 13.2 `app.py`

Read-only (Streamlit). No computation, no network, no key. Banners for coverage, hand-trace status and MOCK appear wherever they apply.

The app follows the demo flow:

1. **เลือกเดือน**
   - Show the members at T: eligible, missing, and the reason for each.
   - Clicking a stock traces it: adj prices used, cutoff date, MOM and LV raw values, rank and quintile, and which sleeve it is in.
2. **อันดับมีความหมายไหม**
   - Rank IC, Q1–Q5, Q5 vs benchmark, the state table with months and episodes, and ActiveDD21 as an explanation.
3. **สภาพตลาดช่วยไหม**
   - All methods plus static_matched on the same months: NAV, quarterly, net/gross, drawdown, turnover, break-even, and the quarters where Both did worse than Factor-only.
4. **การทดลองของ Agent**
   - Hypothesis, parent_run_id, the one changed rule, before/after cost, and the rendered memo.
5. **Holdout** — shown only if `holdout/report/` exists.

A test asserts that every number displayed equals its value in `metrics.json`.

---

## 14. Ledger and manifest

**`runs/ledger.csv`** (append-only). Write one row per method per run.

Columns:
- run_id, created_utc, git_commit, config_hash, snapshot_id
- period, actor (human | agent | system)
- experiment_type, params_json, parent_run_id
- method, cost_bps, haircut
- net_sharpe_m, gross_sharpe_m, n_months
- g0_pass, status (valid | invalid | rejected | adopted | holdout)
- llm_cost_usd, notes

**`run_manifest.json`:** command, git commit and dirty flag, full config and hash, snapshot_id, package versions, seed, UTC times, and output sha256s and determinism hashes.

**Determinism hash** = sha256 of `pd.util.hash_pandas_object(df.sort_values(keys).reset_index(drop=True), index=False).values.tobytes()`.

---

## 15. Tests (offline fixture)

`tests/fixtures/make_synthetic.py` (seeded) builds a fake market: 80 ids over 2014–2021, with membership changes, a planted momentum effect, a 2:1 split, a dividend, a termination while held, a gap that resumes, a pending name at the end of data, a rename, a reused ticker, and a missing open on T+1. It also generates ^GSPC, DTB3 and French Mom.

| Test | Asserts |
| --- | --- |
| canary | `PITView` raises past as_of; holdout dates raise `HoldoutSealedError`; the coverage report has no dates ≥ holdout start |
| future_corruption | randomizing prices after T leaves scores, states and targets at T identical |
| adjusted_prices | adj returns match Adj Close returns across the split and the dividend |
| ticker_map, reuse_guard | the rename keeps its history; reused-ticker days are missing |
| price_status | gap, terminated and pending are each handled as in §9.3 rule 6 |
| eligibility | below min_eligible, the factor is skipped and its weight moves |
| missing_open | the trade is deferred and cash is held |
| accounting, determinism | the NAV identity holds daily; two runs give identical hashes |
| states | the 756-day percentile excludes T; RS63 sign maps to the right weights; static_matched equals the average weight |
| metrics | IC, NW t and DSR match hand-computed examples |
| gates | crafted metrics give the expected pass/fail |
| check_memo, runner_guard | stray numbers and out-of-registry, holdout or over-budget proposals are rejected |
| holdout_guard | refuses without tag, clean tree, hashes or TTY; the second run is refused |
| checkpoints | real-data commands refuse until `human_checks.yaml` is set |
| app_numbers | displayed numbers equal `metrics.json` |

---

## 16. CLI (`run_lab.py`, typer)

```
fetch [--fixture] | build [--fixture]
backtest --period train|validation [--methods all] [--config PATH] [--fixture]
gates (--run ID | --latest) [--fixture]
handtrace --date 2010-12-31 --n 3
agent [--fixture]
holdout --plan holdout_plan.md        # human only
```

Every command writes `run_manifest.json`, exits non-zero with a clear message when a guard fails, and prints where its outputs are.

---

## 17. Build plan (copy into PROGRESS.md)

### M0 · Scaffold and prereg

- [ ] uv project on Python 3.12, pinned deps, ruff, pytest, `.gitignore`, `.env.example`, `.claude/settings.json`
- [ ] `config.py` (pydantic + hash), `experiment.yaml`, `fixture.yaml`
- [ ] `manifest.py`, `ledger.py`, `checkpoints.py`, `human_checks.yaml`, `QUESTIONS.md`
- [ ] synthetic fixture
- [ ] CLI stubs
- [ ] `prereg.md` copied from §2, with every CONFIRM item listed at the top

**DoD:** green tests; `--help` lists all commands.
→ **STOP:** human checks the CONFIRM items against the Master Spec, sets `prereg_approved`, and runs `git tag prereg-v1`.

### M1 · Data

- [ ] fetch with resume and manifest
- [ ] build: calendar, universe, ticker candidates, reuse guard, adjustment, quality flags, overrides, price status, split, `PITView`
- [ ] coverage report (dates ≤ 2018 only, two ratios)
- [ ] tests: canary, adjusted_prices, ticker_map, reuse_guard, price_status, checkpoints
- [ ] real fetch and build; set `snapshot_id`

→ **STOP:** human confirms the ticker map and accepts the coverage.

### M2 · Engine, ledger, G0

- [ ] ledger and manifest wired into the engine; G0 checks in `gates.py`
- [ ] states (756-day stress), signals, sleeves, benchmarks, RS63, ActiveDD21
- [ ] weights for all methods plus static_matched; execution with costs, cash, haircut and price status
- [ ] tests: future_corruption, eligibility, missing_open, accounting, determinism, states
- [ ] `handtrace` export (T = 2010-12-31; 3 ids: highest liquidity, median, one that later terminates), with spreadsheet instructions
- [ ] real `backtest --period train` passes G0

This phase does not block on the hand trace; the app shows its banner until the human verifies.

### M3 · Evaluation and gates

- [ ] §11 metrics + schema; G1, G3a, G3b
- [ ] real backtests on train and validation; `gates --latest`
- [ ] app sections 1–3 with the trace view; test app_numbers

### M4 · Agent demo

- [ ] registry, report, llm (mock + anthropic), runner, memo, check_memo, reviewer, G4
- [ ] one demo experiment on validation (buffer 0.25 by default); app section 4 with the MOCK label when mock is used
- [ ] tests: check_memo, runner_guard

### M5 · Holdout command and finish

- [ ] `holdout.py` and CLI with all guards, fixture-tested only; app section 5
- [ ] `README.md`: how to run, what each gate means, banners, and limitations
  - delisted prices missing from free data
  - equal weight only
  - flat cost model
  - few stress episodes
  - LLM prior knowledge
  - static_matched is not investable
- [ ] full test suite green; the app starts with no `.env`

→ **STOP:** human writes `holdout_plan.md`, tags `holdout-ready`, and runs the holdout.

### Extensions (only when the human asks)

- **E1** Fama–MacBeth with controls (BETA252, REV21, LADV63) via `linearmodels` with a kernel covariance; spanning regression on FF5 + Mom; placebo signals.
- **E2** Agent with 20 trials per session and PBO via CSCV (16 blocks).
- **E3** Monthly forward paper test with decay alerts.
- **E4** The other Master Spec rules as separate experiments: Market-only up_calm 0.65, absolute downside, expanding stress window. Change one at a time against the locked baseline.

---

## 18. Pitfalls

- **yfinance:** pass `auto_adjust=False` explicitly. Results come back with MultiIndex columns. Convert timezones to naive dates. Map `.` to `-` in symbols.
- **Constituents file:** a ticker rename looks like a removal plus an addition. Rows before 2001 are incomplete.
- **Units:** French files and DTB3 are in percent. DTB3 uses `.` for missing values.
- **Month-ends:** take them from the trading calendar, never from `resample('M')`.
- **Stress percentile:** use the 756 days **before** T. Do not include T.
- **Static-matched:** compute it over the same period it is compared on, and label it non-investable.
- **Chat:** never print holdout numbers while developing.
