# Pre-registration — S&P 500 Factor Lab (v3)

Status: **DRAFT until the human sets `prereg_approved: true` and creates tag `prereg-v1`.**
After `prereg-v1`, nothing below changes without a new tag the human approves.
The research spec below is copied verbatim from CLAUDE.md §2.

## CONFIRM items — check each against the Master Spec before approving

`docs/MASTER_SPEC.md` was not present when this file was written (QUESTIONS.md Q1), so none of
these could be cross-checked by the agent.

| # | Item | Value locked here | Where |
|---|------|-------------------|-------|
| C1 | Factor strength, relative | Active63_f = 63-day sleeve return − 63-day EW benchmark return; RS63 = Active63_MOM − Active63_LV; RS63 > 0 → Momentum stronger, < 0 → Low Vol stronger; undefined if either sleeve lacks 63 days | §2.5 |
| C2 | market_only weights (w_MOM) | up_calm 0.50 · up_stress 0.50 · down_calm 0.40 · down_stress 0.25 | §2.6 |
| C3 | factor_only weights (w_MOM) | RS63 > 0 → 0.65 · RS63 < 0 → 0.35 · zero or undefined → 0.50 | §2.6 |

## Interpretations the agent had to make (please confirm or correct)

| # | Interpretation | Detail |
|---|----------------|--------|
| I1 | Primary contrast direction | One-sided test of **mean(Up) − mean(Down) > 0** for Momentum Q5−Q1 (momentum weaker in Down trend, Daniel–Moskowitz direction). Up = up_calm ∪ up_stress, Down = down_calm ∪ down_stress. |
| I2 | Gate periods | G3a must pass in train **and** validation; G3b's DSR ≥ 0.95 must hold in train **and** validation (least-flattering reading). |
| I3 | Break-even cost | Smallest cost (bps per side) at which a method's net Sharpe falls to the EW benchmark's gross Sharpe, by bisection on [0, 500], tol 0.5. |

Every other implementation choice is in QUESTIONS.md.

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

## Addendum E5 (draft — needs human approval and re-tag)

Extension E5 (AI factor mining) was requested by the human on 2026-11-28 (design:
`docs/superpowers/specs/2026-11-28-llm-factor-mining-design.md`). It is **not approved** until the human
commits this section (edited if needed) and moves tag `prereg-v1` to that commit. Until then every
real-data `run_lab.py mine ...` command refuses; the fixture works.

- **What is tested.** Stock-ranking formulas proposed by an LLM (Claude or GPT) or a mock, written in a
  restricted formula language, computed point-in-time at each rebalance date T for the members priced at T.
- **G5 thresholds:** IC > 0 and NW t ≥ `gates.t_new` (3.0); Q5−Q1 > 0 and t ≥ 3.0; |rank corr| ≤ 0.7 vs MOM, LV and earlier G5 passers (same snapshot); causality check passes; coverage ≥ 0.80; DSR ≥ `gates.dsr_min` (0.95) with N = all `mined_factor` ledger rows in train.
- **DSR / ledger statistic:** monthly Sharpe of (Q5 sleeve net return at 7 bps − EW gross return).
- **DSL limits:** expression length ≤ 250 chars, tree depth ≤ 6, window ≤ 252, ≤ 3 numeric constants that are not windows.
- **Fields:** `adj_close adj_open adj_high adj_low volume ret`. Operators: `+ - * /`, unary `-`, `abs log sign delay delta ts_mean ts_std ts_min ts_max ts_sum ts_rank ts_zscore ts_corr rank zscore winsor`. Nothing looks forward.
- **LLM input:** train-period aggregates only; no dates, tickers, validation or holdout values.
- **Validation confirm:** once per frozen shortlist (hash); `shortlist_max` from config; results never sent to the LLM.
  The shortlist is the G5 passers that still have DSR ≥ 0.95 with the number of trials at freeze time, best
  IC t first. A formula is confirmed when validation mean IC > 0 and mean Q5−Q1 > 0, overall and in each
  half of validation (`evaluation.subperiods.validation`).
- **Trials.** Every formula handed to the evaluator is one ledger row (`experiment_type=mined_factor`,
  period train), including parse errors, limit violations and duplicates; an LLM round with no valid reply is
  a row `mined_factor_llm_error`. These rows also count in the N of the baseline DSR (stricter, never looser).
- **Holdout.** E5 never reads the holdout. Taking a mined formula into the holdout is not covered by this
  addendum and would need its own amendment.
