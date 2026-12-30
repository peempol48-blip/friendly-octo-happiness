> V3 overrides and tested scope are in V3.md and BUILD_STATUS.md. Earlier requirements remain design targets.

# Acceptance tests and final delivery checklist

Codex must implement and run tests, not merely copy this checklist. Use deterministic independent fixtures, assert expected values and negative paths. Every check records pass/fail/skipped with reason. Test names may change but coverage must remain. Do not tune to synthetic alpha.

## Fixture design
Generate regular-session bars for SPY and at least 24 synthetic security IDs spanning at least 4 sectors, 2015 warm-up plus 2016–2023 event coverage. Fixed seed 42; deterministic factor shocks + noise, plausible positive OHLC, corporate action examples; at least 160 independent event date groups with varied types, distribute across train/calibration/holdout so calibration/rejection paths can be exercised. Explicit events before open, within session, after close, holiday/weekend, duplicate stories, updates, unknown family in later test, null effect, positive competition, negative contagion, overlapping events, missing prices and dated graph edge. Generate only synthetic names/IDs (optional NVDA-like example explicitly synthetic). Include failed hypotheses; no future return used to select events. Small hand-crafted fixtures for exact arithmetic and timestamp edge cases separate from large demo.

| ID | Required automated assertion |
|---|---|
| T01 | Config rejects invalid mode, horizons, fee/cap and split dates; fixture cannot read research data by accident. |
| T02 | Missing research file returns BLOCKED_DATA, no fixture substitution, meaningful audit. |
| T03 | Duplicate news versions dedup but distinct event updates retain timestamps and cluster ID. |
| T04 | Holiday, weekend, DST, early close and after-close checkpoint / entry rules match exchange calendar. |
| T05 | Date-only news never used before conservative available_at; unreliable date excluded. |
| T06 | PIT membership, sector, ticker changes, expired/future edges and revised filings do not leak. |
| T07 | Change rows with available_at > decision_at: frozen feature vector and prediction unchanged. |
| T08 | Mutate future outcomes: earlier retrieval/feature snapshot unchanged; own cluster excluded. |
| T09 | OLS market model and AR/CAR agree with hand-calculated example, e.g. alpha=0, beta=1, stock 3%, market 1% => AR 2%; next stock -1%, market 0% => CAR 1%; raw compound differs. |
| T10 | Missing event windows, zero volume denominator and incomplete benchmark explicitly flagged/null. |
| T11 | No OHLCV-only row labeled observed fund flow; pressure and observed flow units/scopes separate. |
| T12 | Competitor exposure on a known synthetic edge, negative contagion and no effect all represented; graph future edge unavailable. |
| T13 | TF-IDF fitted on training only; similar but future/unmatured event excluded; contrary evidence preserved. |
| T14 | Prediction starts at next valid scheduled open, not event price; h=1 exit next trading-session open, benchmark aligned. |
| T15 | Split/dividend example reconciles return; missing terminal/delisting blocks full-universe claim. |
| T16 | All folds ordered; no shared event/date group, purge interval crossing split, embargo recorded. |
| T17 | Leave-one-family-out excludes family from both train/calibration, then tests later occurrences. |
| T18 | Calibration absent class or insufficient independent groups => unsupported/null; never invent probabilities. |
| T19 | OOD/novel event returns qualitative scenario + abstain when unsupported; probabilities if supported in [0,1]. |
| T20 | Overlapping mechanisms allowed; probability estimates do not require unrelated marginals sum to one. |
| T21 | Post-checkpoint data changes new prediction only; prior prediction immutable. |
| T22 | Policy Candidate/Wait/Abstain exact reason codes, threshold and risk boundaries, unknowns not ranked. |
| T23 | Paper portfolio cash + marked holdings = NAV within tolerance; no negative cash/leverage, no duplicate positions; cap enforcement. |
| T24 | Entry and exit fees charged once, dividends/splits handled, missing exit flagged, cost stresses reconcile to own trade ledger. |
| T25 | Baselines use same eligible universe and timestamps; fixed final holdout not used for tuning. |
| T26 | Event/date-group bootstrap uses independent groups rather than stock row resampling; too-few-groups status. |
| T27 | Run twice same seed/config/raw hashes yields identical substantive tables/metrics (ignore run IDs/wall clock). |
| T28 | Dashboard reads artifacts, shows fixture/research status and unavailable flows; no network required. |
| T29 | CLI stage detects stale upstream hash; incomplete run cannot masquerade as complete. |
| T30 | Report labels simulated data, limits, failed models, coverage, abstention, actual test results; no invented alpha. |

## Required artifact schema (minimum)
- `manifest.json`: run_id, mode, seed, config hash, raw hashes/rights, package/model versions, execution timestamp, status, artifacts with hashes, limitations.
- `data_audit.json`: required and optional checks, coverage, event groups and blockers.
- `events.parquet`, `event_impacts.parquet`: IDs, event/availability times, horizon/window, AR/CAR/raw return, quality flag.
- `rotation_evidence.parquet`: event/security or sector ID, timestamp, measure, type (observed/pressure/inferred), value/units, evidence source.
- `graph_edges.parquet`, `knowledge.parquet`: dated links and hypothesis support/counterevidence, counts, provenance.
- `features.parquet`, `outcomes.parquet`: as-of metadata and separate executable return labels.
- `predictions.parquet`, `decisions.parquet`: horizon, raw/excess probability and expected return, interval, OOD, counts, status, rationale and model version.
- `trades.parquet`, `portfolio.parquet`: paper only, order/entry/exit, notional, fee, cash, positions, daily NAV and benchmark.
- `validation.json`: fold dates/counts, leakage tests, baseline/OOS metrics, cost sensitivity, confidence intervals, coverage and skipped diagnostics.
- `report.md`, `BUILD_STATUS.md`, `README.md`, `uv.lock`, source/test directories and dashboard. Optional plots HTML, CSV exports.

## Gate completion record
G0–G6 in WORKFLOW.md each have command, exit code, outputs, tests, issue/fix, remaining blockers. Final verify uses `uv sync --extra dev`, `uv run rotation run --config configs/fixture.yaml --mode fixture`, `uv run pytest -q`, `uv run ruff check .`, dashboard headless smoke and `uv run rotation audit --config configs/research.yaml --mode research`. Provide Windows verify.ps1 and cross-platform Python verification or equivalent. Do not claim research complete if audit blocked. Distinguish software completeness, actual data coverage, and alpha evidence. If tooling or context budget interrupts run, retain exact resume point and never promise an unfinished gate passed.
