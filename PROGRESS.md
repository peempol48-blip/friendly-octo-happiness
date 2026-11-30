# PROGRESS — S&P 500 Factor Lab (v3)

Copied from CLAUDE.md §17. Ticked tasks carry the date and a one-line note.
Rulings and ambiguities live in QUESTIONS.md.

### M0 · Scaffold and prereg

- [x] uv project on Python 3.12, pinned deps, ruff, pytest, `.gitignore`, `.env.example`, `.claude/settings.json` — 2026-11-27: Python 3.12.12, numpy pinned <2.4 (pandas 2.3 warns on numpy 2.5)
- [x] `config.py` (pydantic + hash), `experiment.yaml`, `fixture.yaml` — 2026-11-27: unknown keys rejected; sha256 of canonical JSON
- [x] `manifest.py`, `ledger.py`, `checkpoints.py`, `human_checks.yaml`, `QUESTIONS.md` — 2026-11-27: append-only ledger with header guard; checks need 3 flags + tag
- [x] synthetic fixture — 2026-11-27: 80 tickers, all §15 special cases, same raw layout as real fetch
- [x] CLI stubs — 2026-11-27: typer, 7 commands, `--help` lists all
- [x] `prereg.md` copied from §2, with every CONFIRM item listed at the top — 2026-11-27: C1–C3 + interpretations I1–I3

**DoD:** green tests; `--help` lists all commands.
→ **STOP:** human checks the CONFIRM items against the Master Spec, sets `prereg_approved`, and runs `git tag prereg-v1`.

### M1 · Data

- [x] fetch with resume and manifest — 2026-11-27: per-ticker retry after batch failure, refuses <50% kept, Safari TLS session probe
- [x] build: calendar, universe, ticker candidates, reuse guard, adjustment, quality flags, overrides, price status, split, `PITView` — 2026-11-27: status judged against dev end; holdout sha+rows only
- [x] coverage report (dates ≤ 2018 only, two ratios) — 2026-11-27: html+csv+summary json with banner flag
- [x] tests: canary, adjusted_prices, ticker_map, reuse_guard, price_status, checkpoints — 2026-11-27: plus quality flags, overrides, unconfirmed rename
- [x] real fetch and build; set `snapshot_id` — 2026-11-27: snapshot 20261127-e9c8ef10 (data_end 2026-11-25), 710/1047 tickers priced; priced share 49% (2001) to 81% (2018), banner on

→ **STOP:** human confirms the ticker map and accepts the coverage.

### M2 · Engine, ledger, G0


- [x] ledger and manifest wired into the engine; G0 checks in `gates.py` — 2026-11-27: G0 computed in engine (accounting, 24-rebalance determinism re-run, targets, holdout hash); failed runs ledgered invalid
- [x] states (756-day stress), signals, sleeves, benchmarks, RS63, ActiveDD21 — 2026-11-27: 15-month sleeve buffer before the first decision
- [x] weights for all methods plus static_matched; execution with costs, cash, haircut and price status — 2026-11-27: costs 0/7/10/20 × haircut base/stress per method
- [x] tests: future_corruption, eligibility, missing_open, accounting, determinism, states — 2026-11-27
- [x] `handtrace` export (T = 2010-12-31; 3 ids: highest liquidity, median, one that later terminates), with spreadsheet instructions — 2026-11-27: real export AAPL / A / GR at 2010-12-31 in reports/hand_trace/
- [x] real `backtest --period train` passes G0 — 2026-11-29 checked: real train runs 20261127T154202_train and 20261128T174602_train both have G0 pass (human set the checkpoints and tagged prereg-v1)

This phase does not block on the hand trace; the app shows its banner until the human verifies.

### M3 · Evaluation and gates

- [x] §11 metrics + schema; G1, G3a, G3b — 2026-11-27: metrics.json validated by schema; gates fail closed on missing values
- [x] real backtests on train and validation; `gates --latest` — 2026-11-29: latest pair 20261128T174602_train / 20261128T174618_validation, G0 pass; G1, G3a, G3b fail (research results, see gates.json)
- [x] app sections 1–3 with the trace view; test app_numbers — 2026-11-27: every metrics-derived cell carries its metrics.json path; AppTest checks the rendered tables

### M4 · Agent demo

- [x] registry, report, llm (mock + anthropic), runner, memo, check_memo, reviewer, G4 — 2026-11-27: structured-output JSON + 2 retries; budget = experiments per parent; rejected proposals ledgered
- [x] one demo experiment on validation (buffer 0.25 by default); app section 4 with the MOCK label when mock is used — 2026-11-27: fixture demo run; real run waits for the checkpoints
- [x] tests: check_memo, runner_guard — 2026-11-27: plus report hygiene (no dates/tickers), mock/real switch, reviewer

### M5 · Holdout command and finish

- [x] `holdout.py` and CLI with all guards, fixture-tested only; app section 5 — 2026-11-27: lock written once guards pass; plan template docs/holdout_plan.example.md; never run on real data
- [x] `README.md`: how to run, what each gate means, banners, and limitations — 2026-11-27
  - delisted prices missing from free data
  - equal weight only
  - flat cost model
  - few stress episodes
  - LLM prior knowledge
  - static_matched is not investable
- [x] full test suite green; the app starts with no `.env` — 2026-11-27: ruff clean, 123 passed; app checked in the browser (real + fixture) and by AppTest with no .env

→ **STOP:** human writes `holdout_plan.md`, tags `holdout-ready`, and runs the holdout.

### Requested by the human (2026-11-28)

- [x] Agent works with GPT as well as Claude — 2026-11-28: OpenAI Responses API with strict JSON schema; `agent.provider` / `--provider`; tests isolated from the human's checks and keys
- [x] Thai usage guide `docs/USAGE_TH.md` — 2026-11-28
- [x] **E5 AI factor mining** (human approved the design and plan, 2026-11-28; plan
  `docs/superpowers/plans/2026-11-28-llm-factor-mining.md`)
  - [x] panel `adj_high`/`adj_low`, `mining:` config, planted-reversal fixture — 086bf55
  - [x] formula DSL (whitelisted `ast`, limits, canonical hash) — 05e8410
  - [x] point-in-time evaluator + causality check — 21b7a1b
  - [x] scoring, gate G5, ledger trial per formula, store, `mine eval` — 9369351
  - [x] AI miner (Claude / GPT / mock), budget, `mine run` — b9050a3
  - [x] validation confirm once per frozen shortlist, Alphalens report, `mine confirm` / `mine report` — e04cd2d
  - [x] app tab "E5 · ค้นหาปัจจัยใหม่", Thai docs, prereg Addendum E5 draft — 329d150
  - [x] verification: fixture end to end, app in the browser, real `build` re-run (old outputs bit-identical,
        two new columns); CLI prints UTF-8 when output is redirected (Windows cp1252 crash fixed)
  - [ ] **human:** approve `Addendum E5` in prereg.md and re-tag `prereg-v1` (QUESTIONS Q8); real-data mining refuses until then

- [x] Results per calendar year (`by_year.csv`, `run_lab.py breakdown`, yearly IC chart in the app) — 2026-11-29: d9c44ce

- [x] One entry point `start_lab.bat` (view / demo / baseline) and the one-stock month path in the app — 2026-11-30:
  32660cf; real baseline 20261130T093905_train / 20261130T093929_validation (G0 pass); AAPL 2010-12-31 checked

### Status check (2026-11-29)

Done by the code: M0–M5, the agent demo, GPT + Claude providers, E5 AI factor mining, per-year results.
Verified: ruff clean, full pytest green (204), real `gates --latest` runs, the app renders every tab on real
data with no exception and with the coverage and hand-trace banners.

Left, and only the human can do it:
- [ ] Q8 / Q7: approve Addendum E5 and the config changes since the tag, commit, `git tag -f prereg-v1`
- [ ] Q6: review the 11 suspect series in `data/overrides_suggested.csv` (copy chosen rows to `data/overrides.csv`)
- [ ] `hand_trace_verified`: recompute the 3 stocks in `reports/hand_trace/` (non-blocking; removes the banner)
- [ ] optional: `agent_real_allowed: true` + an API key to use Claude/GPT instead of the mock
- [ ] optional: supply `docs/MASTER_SPEC.md` and `docs/literature_mapping.md` (Q1, Q2)
- [ ] optional: approve Addendum E6 in prereg.md (walk-forward method choice, placebo controls for mined
  formulas, extra reporting; QUESTIONS Q9) and re-tag; the code is built after approval
- [ ] last: write `holdout_plan.md`, tag `holdout-ready`, run `run_lab.py holdout` once (STOP M5)

### E7 · Factor Research Agent (human approved the design and plan, 2026-11-30)

Design `docs/superpowers/specs/2026-11-30-factor-research-agent-design.md`, plan
`docs/superpowers/plans/2026-11-30-factor-research-agent.md`. Loop rule: take the first unticked task, tests
first on the fixture, `uv run ruff check . && uv run pytest -q` green, tick, commit `[E7] <task>`, continue.

- [x] 1 prereg addendum drafts (E5 revised, E7), this section, `require_prereg_sections` — 2026-11-30: drafts in prereg.md (E5 unit rule, E7.1–E7.5), QUESTIONS Q10; guard names every missing section
- [x] 2 config `research:`; unitless mock formulas — 2026-11-30: `ResearchCfg` (7 keys); config hash changes, so the next real baseline is a new pair
- [x] 3 DSL unit rule (price and volume levels only inside same-stock ratios) — 2026-11-30: `unit()` in dsl.py, 15 level formulas rejected and 14 unitless accepted in tests; stored level passes ignored; R25
- [x] 4 restatement invariance check — 2026-11-30: `restatement_ok` fails on 4 planted level formulas, passes 11 unitless ones; part of the G5 causality check
- [x] 5 survivorship diagnostics and the "not testable" label — 2026-11-30: `reports/survivorship.json` from `build` (exit coverage, terminated count, EW−SPY gap, haircut sensitivity); banner; `gate_labels`
- [x] 6 post hoc diagnostics, E6.3 reporting, baseline reuse — 2026-11-30: `diagnostics_posthoc.json` beside gates.json (PSR vs static, Sharpe the DSR leg needs, distinct trials, minimum detectable IC); `open --mode baseline` re-uses a pair unless `--force`
- [x] 7 E6.1 walk-forward method choice, gate WF — 2026-11-30: `run_lab.py walkforward`; one ledger row per run pair (period `walkforward`), second call re-uses the result; real data needs Addendum E6 at the tag
- [x] 8 E6.2 placebo controls, gate G5p — 2026-11-30: `run_lab.py mine placebo`; G5p needed for the shortlist; 50 seeded unitless random formulas; placebo rows carry no Sharpe (R26)
- [x] 9 research roles: critic, analyst, family direction — 2026-11-30: `src/research/roles.py` (mock + LLM critic and analyst, `next_family`, `near_miss`); family column in the mining store; R27
- [x] 10 research loop: step machine, resume, `research` command, launcher mode — 2026-11-30: `run_lab.py research [--resume]`, `start_lab.bat research` (mode 4), demo runs the loop; state in `runs/research/<session>/`; vetoed formulas traced, not trials
- [x] 11 research report rendered from result files — 2026-11-30: `runs/research/<session>/report.md` (English); template has no number of its own (`check_template`), unresolved placeholders are an error
- [x] 12 forward test: `forward record | score` — 2026-11-30: `forward/<YYYY-MM>/` (targets, members, meta), append-only `forward/ledger.csv`, `forward/scores.csv`; refuses before `holdout/.lock`; fixture-tested only, the Yahoo fetcher is untested until first real use
- [x] 13 app: research tab, testability labels, post hoc panel — 2026-11-30: tab "วงจรวิจัยของ Agent" (steps, trace, lessons, report); labels beside G1 and G5 when survivor-only; folded post hoc panel; R28
- [x] 14 ticker-map suggestions — 2026-11-30: `run_lab.py tickermap suggest` writes `data/ticker_map_suggested.csv` (groups one_to_one / many / no_gain); never writes ticker_map.csv
- [x] 15 English README, architecture, CI workflow, generated results block — 2026-11-30: README rewritten (results block from `run_lab.py readme-table`), `docs/ARCHITECTURE.md` (2 Mermaid diagrams), `.github/workflows/ci.yml` (not run yet: nothing pushed), Thai docs sections 4.6, 4.7 and the new tab
- [x] 16 final verification; one real `research` run if the tag carries the addenda — 2026-11-30: ruff clean, 362 passed; `open --mode demo --no-app` from an empty fixture root exits 0 with every research step done or skipped; app checked in the browser on a fresh server (real source: tab shows how to start; fixture source: session, MOCK label, report; no console or server error). **Real `research` run not done:** tag `prereg-v1` (at `64d8295`) carries Addendum E5 only, so the command refuses until H1

Status (2026-11-30): tasks 1–16 are built and verified on the fixture. Still open, and only the human can do
it: H1 below (then `start_lab.bat research` runs the loop on real data once and `run_lab.py readme-table`
refreshes the README block), then H2. The CI workflow has never run (nothing is pushed). No screenshot files
were produced (no tool in the build session writes image files). The real Yahoo fetcher of `forward record` is
exercised by no test; its first real use is after the holdout is opened.

Human steps:
- [ ] **H1 (once, before the first real `research` run):** read `prereg.md` Addendum E5 (revised), E6 and E7; edit if wanted;
  commit; `git tag -f prereg-v1` (QUESTIONS Q7–Q10). Optional: API key in `.env` + `agent_real_allowed: true`
  (otherwise the mock roles run); rows in `data/ticker_map.csv` / `data/overrides.csv`; yes or no to trying the
  free WIKI Prices archive (plan task 17).
- [ ] **H2 (after task 16):** `holdout_plan.md`, `git tag holdout-ready`, run the holdout once; then
  `run_lab.py forward record` monthly; push to GitHub and choose a license.

### Extensions (only when the human asks)

- **E1** Fama–MacBeth with controls (BETA252, REV21, LADV63) via `linearmodels` with a kernel covariance; spanning regression on FF5 + Mom; placebo signals.
- **E2** Agent with 20 trials per session and PBO via CSCV (16 blocks).
- **E3** Monthly forward paper test with decay alerts.
- **E4** The other Master Spec rules as separate experiments: Market-only up_calm 0.65, absolute downside, expanding stress window. Change one at a time against the locked baseline.

---

