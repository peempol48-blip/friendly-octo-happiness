# AI Factor Mining (E5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let Claude/GPT/mock propose factor formulas in a restricted DSL, compute them point-in-time, judge them with gate G5 (t ≥ 3, DSR, redundancy, causality), confirm a frozen shortlist on validation once, export Alphalens reports, and show it all in the app.

**Architecture:** New package `src/mining/` (dsl → evaluate → score → miner → confirm → report) on top of the existing engine pieces (`PITView`, `forward_returns`, `quintiles`, `simulate`, ledger, LLM providers). Results live in `runs/mining/<session_id>/`; every evaluated formula is a ledger trial.

**Tech Stack:** Python 3.12, pandas 2.3, numpy, statsmodels, typer, streamlit, alphalens-reloaded (new), existing anthropic/openai SDK wrappers.

**Spec:** `docs/superpowers/specs/2026-11-28-llm-factor-mining-design.md`

## Global Constraints

- CLAUDE.md §3 hard rules apply unchanged (no look-ahead via PITView, holdout sealed, every real-data evaluation is a ledger trial, code decides, no invented numbers, never weaken tests, human checkpoints untouched, keys from env only, determinism).
- G5 thresholds: IC > 0 and NW t ≥ `gates.t_new` (3.0); Q5−Q1 > 0 and t ≥ 3.0; |rank corr| ≤ 0.7 vs MOM, LV and earlier G5 passers (same snapshot); causality check passes; coverage ≥ 0.80; DSR ≥ `gates.dsr_min` (0.95) with N = all `mined_factor` ledger rows in train.
- DSR / ledger statistic: monthly Sharpe of (Q5 sleeve net return at 7 bps − EW gross return).
- DSL limits: expression length ≤ 250 chars, tree depth ≤ 6, window ≤ 252, ≤ 3 numeric constants that are not windows.
- Fields: `adj_close adj_open adj_high adj_low volume ret`. Operators: `+ - * /`, unary `-`, `abs log sign delay delta ts_mean ts_std ts_min ts_max ts_sum ts_rank ts_zscore ts_corr rank zscore winsor`. Nothing looks forward.
- LLM input: train-period aggregates only; no dates, tickers, validation or holdout values.
- Validation confirm: once per frozen shortlist (hash); `shortlist_max` from config; results never sent to the LLM.
- Real-data mining requires the existing checkpoint guard AND the text `Addendum E5` in `prereg.md` at tag `prereg-v1`.

## Review Focus

1. A formula that yields all-NaN or constant values (e.g. `ts_std(volume*0, 5)`) → rejected with reason `coverage`, no crash (test in Task 4).
2. Division by zero / infinities → become NaN, never inf in outputs (test in Task 3).
3. Windows longer than the available history early in train → NaN for those months, coverage reflects it (test in Task 3).
4. The same formula written differently (whitespace, `a+b` vs `b+a`) → detected as a duplicate by canonical form (test in Task 2).
5. LLM returns malformed JSON / unknown operator / too many formulas → schema or parser rejects, the rejection is ledgered, the session continues within budget (test in Task 5).

---

### Task 1: Panel high/low, config `mining:`, planted fixture

**Files:** Modify `src/data/build_panel.py` (PANEL_COLS, `adjust`), `src/config.py` (MiningCfg), `config/experiment.yaml`, `config/fixture.yaml`, `tests/fixtures/make_synthetic.py`. Test: `tests/test_build.py`, `tests/test_config.py`, `tests/test_fixture.py`.

**Interfaces:** Produces panel columns `adj_high`, `adj_low`; `cfg.mining` with fields `rounds:int, per_round:int, max_candidates:int, max_usd_per_session:float, shortlist_max:int, max_corr:float(0.7), min_coverage:float(0.8), max_len:int(250), max_depth:int(6), max_window:int(252), max_consts:int(3), causality_checks:int(3), mock_expressions:list[str]`; `make_synthetic(root, seed, planted: str|None=None)` with `planted="reversal"` adding a one-month reversal effect.

- [ ] Step 1: tests — `test_adj_high_low_bracket_close` (adj_low ≤ adj_close ≤ adj_high where finite, split day unchanged ratio); `test_mining_config_loads` (values above); `test_planted_reversal_only_when_asked` (default fixture bytes unchanged vs planted differs; planted: mean monthly rank IC of `-(1-month return)` vs next-month return > 0.15 over train months).
- [ ] Step 2: run → fail. Step 3: implement. Step 4: run → pass + full `tests/test_build.py`. Step 5: commit `[E5] panel high/low, mining config, planted fixture`.

### Task 2: DSL — `src/mining/dsl.py`

**Interfaces:** `class DSLError(Exception)`; `@dataclass(frozen) Node(op:str, args:tuple, value:float|None)`; `parse(expr:str) -> Node` (Python `ast` in eval mode, whitelist only); `canonical(node) -> str` (commutative `+ *` args sorted); `ast_hash(node) -> str` (sha256[:16] of canonical); `complexity(node) -> dict(length, depth, n_consts, max_window, history)`; `validate(node, mcfg) -> None` (raises DSLError with reason); `FIELDS`, `OPERATORS` (name → (arity, window_arg_positions)).

- [ ] Tests (`tests/test_mining_dsl.py`): valid formula parses; unknown name/attribute/call-on-call/keyword/lambda/subscript rejected; window must be int 1..252; `delay(x,0)` rejected; depth/length/consts limits; Review Focus 4 (`ts_mean(ret,5)+rank(volume)` == `rank(volume) + ts_mean(ret, 5)` hash); `history` = sum of nested windows + 1.
- [ ] Implement, pass, commit `[E5] formula DSL`.

### Task 3: Evaluator + causality — `src/mining/evaluate.py`

**Interfaces:** `factor_at(view, ids:list, node) -> pd.Series` (index ids, float, NaN when undefined; reads only `view.tail(field, history)`); `causality_ok(panel, node, ids_by_t:dict, ts:list, n:int, seed:int) -> bool` (rebuild a Panel copy whose wide frames for used fields are randomly scaled after T; values at T must be bit-identical incl. NaN).

- [ ] Tests (`tests/test_mining_evaluate.py`): hand-computed values for `delay`, `ts_mean`, `ts_rank`, `rank`, `ts_corr` on a tiny panel; Review Focus 2 (`ret/0` → all NaN, no inf); Review Focus 3 (window longer than history → NaN); `causality_ok` True for a valid formula and False for a deliberately leaking evaluator (monkeypatched to read one row past T).
- [ ] Implement (wide frames rows=days cols=ids; rolling with `min_periods=ceil(0.8*n)`), pass, commit `[E5] formula evaluator and causality check`.

### Task 4: Scoring, G5, ledger, store, `mine eval`

**Files:** Create `src/mining/score.py`, `src/mining/store.py`; modify `src/gates.py` (`g5_gate`), `src/ledger.py` (`trials_matching`), `src/checkpoints.py` (`require_prereg_section`), `run_lab.py` (`mine` sub-app). Tests: `tests/test_mining_score.py`, `tests/test_cli_mining.py`.

**Interfaces:** `score_candidate(md, cfg, node, ts, t_end, seed) -> dict` (keys: ic{mean,nw_t,icir,n}, q5_q1{mean,nw_t}, active{sharpe_m, mean, n} (Q5 net 7 bps − EW gross, via `sim_inputs`/`simulate`), corr_mom, corr_lv, coverage, turnover, causality); `g5_gate(cfg, cand:dict, dsr:float, max_corr_seen:float) -> dict(pass, reasons, checks)`; `trials_matching(path, period, experiment_type) -> (n, var)`; store: `new_session(paths, kind) -> Path`, `save_candidates(dir, rows)`, `load_candidates(paths, snapshot_id=None) -> DataFrame`, `passed_hashes(paths, snapshot_id)`; ledger rows: `experiment_type=mined_factor, method=factor_active, params_json={"expr","hash"}, status valid|rejected, notes=reason`; `evaluate_expressions(cfg, paths, exprs, actor, session_dir) -> DataFrame` (parse→validate→dedupe→score→G5→ledger, used by eval and run); CLI `mine eval --expr --fixture`.

- [ ] Tests: on planted fixture `-ts_sum(ret,21)` passes G5 with t ≥ 3; on default fixture 10 noise formulas → at most 1 passes (distribution check); Review Focus 1 (`ts_std(volume*0,5)` rejected `coverage`); duplicate of an earlier candidate rejected `duplicate` and still ledgered; every candidate appears once in ledger; real-data `mine eval` refused without `Addendum E5` at the tag (temp repo).
- [ ] Implement, pass, commit `[E5] candidate scoring, G5 gate, ledger, mine eval`.

### Task 5: Miner — `src/mining/miner.py`, `schemas/factor_proposal.schema.json`

**Interfaces:** refactor `JSONProposalAgent.ask_json(cfg, payload:dict, schema:dict, system:str, validate:callable) -> (obj, cost)` (Claude and GPT `_ask` take schema/system/name); keep `propose()` behaviour; `MockMiner.propose_factors(inp, cfg) -> (list[dict], 0.0)` from `cfg.mining.mock_expressions`; `build_miner_input(history_df, cfg) -> dict` (operators, fields, limits, base factors MOM/LV formulas, tried formulas with train ic/t/status/reason; no dates/tickers); `run_mining(cfg, paths, checks, provider, rounds, log) -> session_dir` (stops at rounds, max_candidates or max_usd_per_session).

- [ ] Tests (`tests/test_mining_miner.py`): mock run writes session with all candidates and ledger rows; input has no `YYYY-MM-DD` or tickers and no validation keys; Review Focus 5 with a fake LLM returning malformed JSON then an unknown operator then valid → rejections ledgered, session finishes; budget stop when cost > cap; existing `tests/test_llm_providers.py` and `tests/test_agent.py` still pass.
- [ ] Implement, pass, commit `[E5] AI miner and mine run`.

### Task 6: Confirm on validation + Alphalens

**Files:** Create `src/mining/confirm.py`, `src/mining/alphalens_report.py`; add `alphalens-reloaded` dependency; CLI `mine confirm`, `mine report`. Tests: `tests/test_mining_confirm.py`.

**Interfaces:** `freeze_shortlist(paths, cfg, snapshot_id) -> dict(hash, ids)`; `confirm(cfg, paths, md) -> dict` (once per hash; ledger rows `period=validation, experiment_type=mined_factor_confirm`; pass = IC>0, Q5−Q1>0, same sign both halves); `export_alphalens(cfg, md, node, ts, t_end, out_dir) -> list[Path]` (prices = adj_open at T+1 indexed by T; saves IC/quantile CSV + PNG; notes "no transaction costs").

- [ ] Tests: planted fixture shortlist confirms; second confirm on same hash refused; confirm results absent from any later miner input; report files exist and IC mean matches our IC on the same dates within 1e-9.
- [ ] Implement, pass, commit `[E5] validation confirm and Alphalens report`.

### Task 7: App tab, docs, prereg addendum draft

**Files:** `src/app_model.py` (`mining_tables(paths)`), `src/app_text.py` (column specs, glossary terms `G5`, `ภาษาสูตร (DSL)`), `app.py` (tab "ค้นหาปัจจัยใหม่"), `docs/EXPLAINER_TH.md` (section + regenerated glossary), `docs/USAGE_TH.md`, `README.md`, `prereg.md` (section `Addendum E5 (draft — needs human approval and re-tag)` with G5 text verbatim from Global Constraints), `QUESTIONS.md`. Tests: extend `tests/test_app_explain.py`, `tests/test_app_numbers.py`.

- [ ] Tests: every mining table cell equals the store file value; mining columns have Thai help; glossary terms in doc; AppTest renders the tab with no exception.
- [ ] Implement, pass, commit `[E5] app tab, docs, prereg addendum draft`.

### Task 8: Verification

- [ ] `uv run ruff check .` clean; `uv run pytest -q` all pass.
- [ ] Fixture end-to-end: `mine eval`, `mine run --provider mock`, `mine confirm`, `mine report` exit 0; app tab shows them (browser).
- [ ] Real data: `build` re-run to add high/low (not a backtest); real `mine run` must refuse until the human tags the addendum.
