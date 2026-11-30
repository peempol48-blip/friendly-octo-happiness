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
- **Unit rule (added 2026-11-30, before any real-data mining run; see Addendum E7.2).** Prices and volume in the
  panel are back-adjusted as of the download date, so a price or volume *level* dated T already contains every
  split and dividend after T. A formula may therefore use levels only inside a same-stock ratio. Units: price
  fields (1,0), `volume` (0,1), `ret` and constants (0,0). `+`/`-` need equal units; `*` adds and `/` subtracts
  them; `delay delta ts_mean ts_min ts_max ts_sum ts_std abs` and unary `-` keep the unit; `ts_rank ts_zscore
  ts_corr sign` are unitless for any input; `log rank zscore winsor` accept only unitless input; the whole formula
  must be unitless. A formula that breaks the rule is rejected at parsing and still counts as a trial.
- **Causality check, extended.** Besides "values at T do not change when data after T is scrambled", the check
  requires restatement invariance: values at T do not change when each stock's whole price history and whole
  volume history are rescaled by per-stock constants.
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

## Addendum E6 (draft — needs human approval and re-tag)

Requested by the human on 2026-11-30 after the per-year results (`by_year.csv`) showed that train
(52 down-trend months of 119) and validation (12 of 96) are very different markets, and that a factor's IC
in one year says almost nothing about the next. It is **not approved** until the human commits this section
(edited if needed) and moves tag `prereg-v1` to that commit; until then no E6 command runs on real data.
Nothing in §2 changes: the train / validation / holdout split, every gate G0–G5 and their thresholds stay as
they are. E6 only **adds** tests and reports. The holdout is never read.

### E6.1 Walk-forward choice of weighting method (adds gate WF)

- **Question.** If, at the end of each year, we pick the weighting method with the best net Sharpe so far and
  hold it for the next year, does that beat `static` out of sample? (A check of RQ3 that does not depend on
  where the train/validation line is drawn.)
- **Candidates.** `static`, `market_only`, `factor_only`, `both` (never `static_matched_*`, which is not
  investable).
- **Folds.** Expanding window. Selection data = holding months from 2001-01 to December of year Y; test =
  the 12 holding months of Y+1. Y = 2005, …, 2017, so test years are 2006–2018 (13 folds, 156 months).
- **Gap (purge).** The decision at the last trading day of December Y is held over January Y+1, so its
  return belongs to the test year and is never used for selection. No other overlap exists (holding = 1 month).
- **Inputs.** The monthly net returns at 7 bps, base haircut, already written by the existing train and
  validation backtests of the same config hash. No new backtest is run.
- **Statistic.** Monthly net excess return of the walk-forward choice minus that of `static`, over the 156
  test months.
- **WF passes when all hold:** mean difference > 0; paired circular block bootstrap (6-month blocks,
  `evaluation.bootstrap.n` draws, seed = config seed + 601) one-sided p < 0.10; the mean difference is > 0 in
  both halves (test years 2006–2012 and 2013–2018).
- **Reported, never gated.** Which method was chosen each year; the same walk-forward for `market_only`
  alone and `factor_only` alone against `static`.
- **Trials.** One ledger row per walk-forward run: `experiment_type=walkforward_methods`,
  `period=walkforward`, `net_sharpe_m` = monthly Sharpe of the difference series. Rows with
  `period=walkforward` do not enter the N of the train or validation DSR.

### E6.2 Placebo controls for mined formulas (adds G5p to G5)

- **Question.** Is a G5 passer better than noise of the same shape, and better than random formulas?
- **Permutation placebo (gate G5p).** For each G5 passer: keep its values at each date T, shuffle them across
  the members priced at T (independently per T), and recompute the mean Rank IC's Newey–West t. Repeat 200
  times with seed = config seed + the formula hash. **G5p passes when the passer's IC t is above the 95th
  percentile of the 200 placebo t values.** A formula must pass G5 and G5p to enter the validation shortlist.
- **Random-formula placebo (reported, never gated).** Once per snapshot, 50 formulas are drawn at random
  from the formula language (same fields, operators and limits as E5; seed = config seed + 701), scored
  exactly like mined formulas on train. The report shows how many pass G5. This is the pass rate of blind
  search, the bar the LLM should beat.
- **Trials.** Placebo evaluations are ledgered as `experiment_type=mined_placebo`. They can never be
  selected, so they do not enter G5's N. They are never shown to the LLM.

### E6.3 Reporting only (no gate changes)

- **Minimum detectable IC.** For each factor and period, report 2 × std(monthly IC) / sqrt(months): the
  mean IC needed for t ≈ 2. This says how large an effect the test could detect.
- **Not enough data.** When a period lacks the months or episodes a gate needs (G3a: ≥ 24 months and
  ≥ 3 episodes per state), the app and memos say "not enough data to decide" next to the gate result. The
  gate itself still fails, as §2.8 says.
- **DSR by family.** Next to each DSR used by a gate (N = all ledger trials in the period, unchanged), report
  a diagnostic DSR with N = trials of the same family only (baseline methods; agent variants; mined formulas).

## Addendum E7 (draft — needs human approval and re-tag)

Requested by the human on 2026-11-30 (design: `docs/superpowers/specs/2026-11-30-factor-research-agent-design.md`):
turn the lab into a Factor Research Agent that runs end to end on free data. It is **not approved** until the
human commits this section (edited if needed) and moves tag `prereg-v1` to that commit; until then the new
real-data commands (`research`, `walkforward`, `mine placebo`, `forward`) refuse and only the fixture works.
Nothing in §2 changes. Gates G0–G5, their thresholds and the verdicts already obtained stay as they are.
The baseline results of 2026-11-27 to 2026-11-30 had been seen when this was written, so everything in E7.4 is
a diagnostic, never a gate.

### E7.1 Survivorship diagnostics and the "not testable" label (reporting only)

- **Why.** The free price source has no history for most companies that left the index. A long–short
  Q5−Q1 on such data is biased, and the bias points against both Momentum and Low Vol (the missing names are
  mostly distressed or acquired). A gate result on such data must say so.
- **Exit coverage.** An *exit* is a member at a universe month-end that is not a member at the next universe
  month-end (dates ≤ 2018-12-31 only). `exit_coverage` = exits that have a price at their last member
  month-end / all exits. Reported for the whole development window and for train and validation separately,
  with the number of terminated names, the yearly return gap between the equal-weight universe and SPY, and
  whether the stress haircut changes any reported number.
- **Label.** When `exit_coverage` < **0.80** (`research.exit_coverage_min`), the app, the research report and
  the README write "not testable on this data: prices of names that left the index are missing; the bias runs
  against Q5−Q1" beside the results of G1 and G5. The gates still pass or fail exactly as §2.8 says.

### E7.2 Unit rule of the formula language

As written in Addendum E5 ("Unit rule" and "Causality check, extended"). No formula had been evaluated on real
data when the rule was added.

### E7.3 Research loop (`run_lab.py research`)

- **Steps, fixed order:** data check → baseline (re-used when config hash and snapshot are unchanged) →
  mining rounds → placebo controls (E6.2) → validation confirm, once per frozen shortlist (E5) → walk-forward
  (E6.1) → report. A finished step is never run again in the same session; a resumed session adds no trial for
  finished work.
- **Roles.** Proposer (E5 miner; also names an idea family), critic, analyst. Each can be Claude, GPT or a mock.
  Every role sees train-period aggregates only: no dates, tickers, prices, validation or holdout values.
- **Critic.** May only veto, and only before evaluation. A vetoed formula is never computed on data, so it is
  recorded in the session trace and is **not** a ledger trial. Every formula handed to the evaluator is a trial
  exactly as in Addendum E5. An unreadable critic reply vetoes nothing.
- **Analyst.** Writes one short lesson per round from that round's train aggregates; lessons are passed to the
  proposer in later rounds.
- **Direction.** The next round's idea family is chosen by a fixed rule: a family whose last
  `research.family_rest_after` (2) rounds produced no G5 pass and no near miss is rested; among the others the
  least-tried family is next. A *near miss* fails exactly one G5 check.
- **Budgets.** `mining.per_round`, `mining.max_candidates`, `mining.max_usd_per_session`,
  `agent.max_usd_per_call` and `research.rounds` (3).
- **Trials.** Unchanged from E5 and E6: N for G5 = all `mined_factor` rows in train.

### E7.4 Diagnostics added after the baseline results were seen (reported, never gated)

Each is stored with `post_hoc: true` and shown with the label "added after the result was seen".

- Probabilistic Sharpe ratio of (dynamic method − static) monthly net excess returns, next to the DSR that G3b uses.
- The monthly Sharpe that the DSR ≥ 0.95 leg requires in each period, next to the equal-weight universe's Sharpe.
- Number of distinct trials (unique config hash × experiment × parameters × method) next to N as §2.8 defines it.
- `open --mode baseline` re-uses the latest valid run pair when config hash and snapshot are unchanged, so
  repeated clicks no longer add trials; `--force` runs a new pair.

### E7.5 Forward test (`run_lab.py forward record | score`)

- Allowed on real data only after `holdout/.lock` exists (the human has opened the holdout once), because the
  signals of the current month need prices from the holdout years.
- `record` writes the month's target portfolios (Momentum Q5, Low Vol Q5, static 0.50, and each formula
  confirmed under E5) for the current index members, once per month, never overwritten, with a hash, to an
  append-only forward ledger. `score` measures their realised return against the equal-weight members and SPY.
- Forward results enter no gate and no DSR. They are reported with the number of months observed.
