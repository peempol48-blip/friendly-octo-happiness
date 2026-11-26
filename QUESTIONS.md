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
