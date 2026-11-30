# QUESTIONS — ambiguities, rulings and things the human should look at

Rule (CLAUDE.md §1): when the spec is ambiguous, pick the option least likely to flatter results,
log it here, and continue. Each entry: **Ruling** — why — cost if wrong.

## Open items for the human

- **Q1. `docs/MASTER_SPEC.md` is absent.** §2 could not be cross-checked against the Master Spec.
  Every CONFIRM item is listed at the top of `prereg.md`; please check them before `prereg_approved`.
- **Q2. `docs/literature_mapping.md` is absent.** CLAUDE.md §2.9 says the human supplies it; it was
  not written from memory. The app shows "literature mapping not supplied" until it exists.
- **Q3. Primary-contrast direction (RQ2).** "Momentum Q5−Q1 in Down trend vs Up trend
  (Daniel–Moskowitz 2016)" is tested one-sided as **mean(Up) − mean(Down) > 0**, i.e. momentum is
  weaker after/during down markets, the Daniel–Moskowitz direction. Please confirm in `prereg.md`.
- **Q4. Which periods a gate needs.** §12 does not say in which period G3a and G3b's DSR are
  judged. Ruling (least flattering): G3a must pass in train **and** validation; G3b's DSR ≥ 0.95
  must hold in both. prereg.md I2.
- **Q5. Break-even cost hurdle.** §2.7 asks for "a break-even cost" without naming the hurdle.
  Ruling: smallest cost at which the method's net Sharpe falls to the EW benchmark's *gross* Sharpe
  (a higher hurdle than zero, so a lower break-even). prereg.md I3.
- **Q6. Suspect series (please review).** The real build flags 11 members whose Yahoo series has a median
  daily dollar volume under $5M while in the index (BBT, CCU, CPWR, EP, GENZ, GR, KG, SII, TKR, WEN, WOR).
  Several are clearly other securities under a reused ticker (GR trades ~$5 on ~5,000 shares a day;
  Goodrich traded ~$80 and was acquired in 2012). They are flagged, not excluded (§9.3 rule 5: never
  silently fixed). Copy the rows you confirm from `data/overrides_suggested.csv` to `data/overrides.csv`
  and re-run `build`. The $5M threshold is a data-hygiene constant in `build_panel.py`, not a §2 rule.

## Process rulings

- **R1. Building past the M0/M1 STOP lines.** The user asked in chat (2026-11-27) to keep building
  until the system is complete and runnable. Ruling: all code for M0–M5 is built and tested on the
  offline fixture, and the real-data `fetch`/`build` (not gated by §4) are run. Nothing a human owns
  is touched: `human_checks.yaml` values stay false, tags `prereg-v1`/`holdout-ready` are not
  created, and real `backtest`/`gates`/`agent` refuse until the human acts. Cost if wrong: the
  human may want to review the prereg before any data is downloaded; the download does not look at
  returns, so the prereg is not contaminated.
- **R2. Planning toolchain.** The research spec (§2) and build plan (§17) are locked in CLAUDE.md,
  so no separate brainstorming/writing-plans document was produced; PROGRESS.md is the execution
  ledger. Cost if wrong: none for the code; only the process record differs.
- **R3. Dependency pins.** `numpy<2.4` (pandas 2.3.3 emits DeprecationWarnings on every Timedelta
  operation under numpy 2.5) and `pandas<3` (3.0 changes default string dtype and copy semantics).
  Both still satisfy §6 (`pandas>=2.2`). Cost if wrong: none functionally.
- **R4. Fixture outputs live under `runs_fixture/`** (data, runs, ledger, holdout), so fixture runs
  never write to `runs/ledger.csv` or `data/`. `runs_fixture/` is git-ignored per §7.

## Engine and evaluation rulings (2026-11-27)

- **R5. Which months a period evaluates.** The first decision date is the last universe month-end before
  the period (so validation's first month, Jan 2011, is decided at 2010-12-31 with train data). Train
  starts at the first month-end of 2001 because the universe starts on 2001-01-01, so Jan 2001 is not
  evaluated. Cost if wrong: one month fewer in train.
- **R6. Sleeve history buffer.** Sleeves and the EW benchmark are simulated from 15 month-ends before a
  period's first decision, so RS63 and ActiveDD21's percentile exist from the start. Every value at T
  uses only data up to T (future_corruption test). Cost if wrong: none for causality; RS63 is
  undefined (neutral weight) in the first months of train either way.
- **R7. EW benchmark.** "Eligible members" = members with a price at T and eligible for at least one
  factor. Cost if wrong: benchmark membership differs slightly from "priced members".
- **R8. Forward return endpoint.** R = adj_open(T'+1)/adj_open(T+1) − 1 when T'+1 is inside the
  period; for the period's last month it ends at adj_close(T'), so train never reads validation prices
  and validation never reads the holdout. Missing exit opens fall back to the last close.
- **R9. Agent variant scope.** hold_buffer changes the holdings of both sleeves in every method; RS63
  and the EW benchmark keep using the plain Q5 sleeves (the signal definition does not change). G4
  compares the variant with its parent on the `static` method (declared before running). Cost if
  wrong: G4 on another method could differ.
- **R10. Agent budget.** "Budget per session" counts experiments per parent run. A rejected proposal is
  written to the ledger with status `rejected` and counts toward N for DSR in its period (conservative).
- **R11. Holdout lock timing.** `holdout/.lock` is written as soon as all guards pass, before any
  computation, so a crash mid-run cannot be retried after a peek. The plan's configs may carry an
  `experiment` (the agent variant) next to `path` and `sha256`.
- **R12. Ledger rows.** One row per method per run at the primary setting (7 bps, base haircut); the
  cost and haircut sensitivity runs are reported in metrics.json but are not separate trials.
- **R13. Determinism of the simulator.** NAV sums run over held names only, so two runs whose id lists
  differ by names never held give bit-identical results (found by G0 on a holdout fixture run).

- **R14. Second LLM provider (user request, 2026-11-28).** The agent can use GPT (OpenAI SDK, `openai`
  package added to the dependencies beyond the §6 list) as well as Claude. `agent.provider` in the config
  chooses (`anthropic` default), `--provider` overrides it; config gained `openai_model` (`gpt-6.2-sol`) and
  `openai_reviewer_model` (`gpt-6-luna`), mirroring the Sonnet/Haiku pair. Gate G4 and every guard are
  unchanged. Cost if wrong: none for results; the config hash changed before `prereg-v1`.
- **R15. Tests are isolated from the human's state (2026-11-28).** Three tests read the real
  `human_checks.yaml`, so they broke once the human set the checkpoints, and one could have called a paid
  API if `.env` held keys. An autouse fixture now gives every test its own all-false checkpoint file and
  removes API keys from the test environment; the two CLI guard tests run against a temporary git repo
  with no tags. The assertions are unchanged (a disabled guard still fails the refusal test).
- **Q7. Config changed after tag `prereg-v1` (please confirm).** The human tagged `prereg-v1` at
  `0db6103`. Adding GPT (R14) added two keys to the `agent:` section of `config/experiment.yaml`
  (`openai_model`, `openai_reviewer_model`) and set `provider: anthropic`. No §2 research value changed,
  but the config hash differs from the runs made under the tag. Re-tag (`git tag -f prereg-v1`) after
  committing if you accept the change; existing runs keep their own config hash in the ledger.
- **R16. Which run pair the app and `gates --latest` use (2026-11-28).** The newest validation run that has
  a valid train run with the same config hash. A newer validation run made under a changed config is skipped
  until its train run exists (before, the app showed "no run pair" in that case).

- **R17. E5 ledger statistic and method name (2026-11-28).** A mined formula's ledger row has
  `method=factor_active` and `net_sharpe_m` = monthly Sharpe of (Q5 sleeve net of 7 bps − EW gross), the
  statistic the design names for the DSR (the design text said `factor_q5q1`; the plan's name is used because
  the number is an active return). `gross_sharpe_m` is the same at 0 bps. The EW benchmark is the backtest's
  (MOM- or LV-eligible members), not a per-formula universe.
- **R18. E5 coverage and empty strategies.** A month counts only with at least `universe.min_eligible`
  priced names with finite values that are not all equal; an all-equal cross-section counts as coverage 0
  (it cannot rank). A formula that never invests gets no Sharpe: its trial counts in N but adds nothing to V.
- **R19. E5 DSR timing.** At evaluation, N = mined_factor rows so far + 1 and V includes this formula's
  Sharpe. When the shortlist is frozen, each passer's DSR is recomputed with the N and V of that moment and
  passers below 0.95 are dropped (later trials raise the bar for earlier passers; least flattering). On the
  fixture, a mock run that includes a sign-flipped twin (Sharpe about −4) is enough to drop the planted
  passer, so this rule bites.
- **R20. E5 confirm halves.** "Same sign in both halves" is read as: mean IC > 0 and mean Q5−Q1 > 0 in
  each half of validation (stricter than checking one of them).
- **R21. E5 failed LLM rounds** are ledgered as `mined_factor_llm_error` (period train, status rejected,
  with the USD spent). They are not formulas, so they do not enter G5's N, but they do enter the baseline
  DSR's N (all rows of the period). Session budget: a round starts only while spend < `max_usd_per_session`,
  and one call may spend at most min(`agent.max_usd_per_call`, what is left); a call that goes over is stopped
  and its cost still counts.
- **R22. Dependency: alphalens-reloaded 0.5.1.** Its dependency empyrical-reloaded pins `peewee<4`, so uv
  moved peewee 4.5.3 → 3.17.3. yfinance 1.8 requires only `peewee` (no version) and imports and opens its
  cache with 3.17.3; research commands never download once `snapshot_id` is set.
- **R23. Alphalens inputs.** Alphalens gets the lab's own factor values and forward returns (terminated
  names at their exit value), so its IC equals the lab's IC exactly (tested to 1e-9). Its period label is
  `21D` (one holding month) because Alphalens needs a timedelta-like label. Quantiles are Alphalens' qcut and
  can differ slightly from the lab's quintiles on ties. No transaction costs in Alphalens.
- **Q8. Approve Addendum E5 (please decide).** `prereg.md` has a draft section "Addendum E5". Real-data
  mining refuses until `prereg.md` at tag `prereg-v1` contains it. If you accept it (edit first if you
  want), commit and run `git tag -f prereg-v1`. Re-run `build` once so the panel gains `adj_high`/`adj_low`
  (no download needed).
- **R24. Real `build` re-run for E5 (2026-11-28).** Re-run from the same snapshot (no download) to add
  `adj_high`/`adj_low`. Fingerprints before and after: universe, calendar, price status, every earlier
  panel column, coverage report and summary, ticker-map candidates and quality flags are bit-identical, so the
  accepted ticker map and coverage still describe this build. The first attempt (output redirected to a file)
  wrote everything and then crashed printing the Thai coverage banner under Windows cp1252; the CLI now
  switches stdout/stderr to UTF-8 (`configure_stdio`, test `tests/test_cli_stdio.py`).
- **Q9. Approve Addendum E6 (please decide; 2026-11-30).** Draft in `prereg.md`: (E6.1) walk-forward choice of
  weighting method, test years 2006–2018, new gate WF; (E6.2) placebo controls for mined formulas, new gate
  G5p (beat the 95th percentile of 200 within-month permutations) plus a reported pass rate of 50 random
  formulas; (E6.3) reporting only: minimum detectable IC, "not enough data" wording, DSR by family. No §2
  value or existing gate changes. Ideas taken from the human's references (purged walk-forward CV; a noise
  control feature). Nothing is built yet: once approved and re-tagged (together with Q7 and Q8 if wanted:
  `git tag -f prereg-v1`), the code is written test-first on the fixture.
- **Q10. Approve Addendum E7 and the revised Addendum E5 (please decide; 2026-11-30).** Drafts in `prereg.md`.
  E5 gains a unit rule for the formula language (price and volume levels are back-adjusted as of the download
  date, so a level dated T contains later splits and dividends; levels are allowed only inside a same-stock
  ratio) and a restatement-invariance check. E7 adds: survivorship diagnostics with a "not testable on this
  data" label (threshold `exit_coverage` < 0.80, reporting only), the research loop and its roles, diagnostics
  labelled "added after the result was seen", and the forward test. No §2 value and no existing gate or verdict
  changes. One tag move covers Q7, Q8, Q9 and Q10: commit, then `git tag -f prereg-v1`.
- **R25. E7 unit rule: test examples changed, assertions kept (2026-11-30).** The formula language now rejects
  price and volume levels outside a same-stock ratio (prereg Addendum E5 "Unit rule"). Five existing tests used
  a level formula as a *valid* example and now use a unitless formula with the same purpose:
  `test_noise_formulas_rarely_pass` (ten unitless noise formulas; it now also asserts that all ten are scored,
  which is stricter), `test_constant_formula_is_rejected_for_coverage` (`ts_std(ret * 0, 5)`),
  `test_duplicates_and_parse_errors_are_rejected_but_ledgered` (`rank(ret)` in place of `rank(volume)`), the
  second formula of the confirm fixture (`log(volume / ts_mean(volume, 21))`), and one LLM reply in the miner
  budget test. Tests that call only `parse()` or `factor_at()` on level formulas are unchanged (the operators
  still compute them). A stored G5 pass whose formula the rule now rejects is ignored by `passed(..., cfg.mining)`,
  so it cannot be shortlisted, used as a correlation reference or reported. The unit check runs last in
  `validate`, so earlier limit errors keep their messages. Cost if wrong: a legitimate level-based idea must be
  rewritten as a ratio.
- **R26. E6.2 placebo rows and the confirm path (2026-11-30).** Placebo evaluations are ledgered as
  `mined_placebo` (period train, methods `permutation_placebo` and `random_formula`) with **no Sharpe**: a control
  is not a strategy, so the row counts in the period's N (§2.8) but adds nothing to V, as R18 does for a formula
  that never invests. They are not `mined_factor` rows, so G5's N is unchanged. The random-formula DSR uses N =
  the number of random formulas and V from their own Sharpes. A shortlist needs G5 **and** a stored G5p pass;
  `mine confirm` computes G5p first, and on real data `mine confirm` and `mine placebo` need Addendum E5 and E6
  at the tag. The two test fixtures that call `confirm()` directly now run the placebo first (setup only).
  The calibration test of the placebo uses iid values in place of a formula (a matched null) because the
  fixture market has planted effects; it was checked to fail when the 95th percentile is replaced by the median.
- **R27. E7.3 roles (2026-11-30).** (a) The idea family of a formula is the *focus family* the loop gave its
  round, not a field the LLM fills in: the E5 proposal schema stays as it is (strict structured output needs
  every property required, and E5 replies have no family). (b) Critic and analyst use the provider's cheaper
  reviewer model. (c) A critic reply that cannot be read vetoes nothing, so every formula is evaluated and
  counted (the stricter outcome). (d) A lesson may not contain a date, a year or a ticker-like token and is at
  most 600 characters; a lesson that breaks this is replaced by a sentence built from the round's counts.
  (e) The mock critic vetoes only an exact duplicate (same canonical form) of a formula already tried or
  repeated in the batch; a formula that does not parse is left to the evaluator, which rejects and ledgers it.
- **R28. E7 app tab (2026-11-30).** The app has one more tab, "วงจรวิจัยของ Agent" (newest research session:
  step statuses, round-by-round trace, lessons, the English report). `test_home_tab_answers_first` lists the
  tabs exactly, so its expected list gained that tab; nothing else in the test changed. The "not testable"
  label is shown beside G1 (tab กฎเลือกหุ้นได้ผลไหม) and G5 (tab AI หาสูตรใหม่) only when
  `reports/survivorship.json` says `survivor_only`. The post hoc numbers sit in a folded panel of the tab
  ปรับตามตลาดช่วยไหม with the label "คิดเพิ่มหลังเห็นผล ไม่ใช่เกณฑ์".
