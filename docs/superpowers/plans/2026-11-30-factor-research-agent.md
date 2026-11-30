# Factor Research Agent (E7) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command (`start_lab.bat research`) runs a code-governed factor research loop end to end (data check → baseline → propose/critique/test/learn rounds → placebo → confirm → walk-forward → report → app), with the E5 price-level leak closed, survivorship measured and labelled, E6 built, a forward test command, and resume-ready docs.

**Architecture:** A deterministic step machine in new package `src/research/` orchestrates existing modules (`engine`, `gates`, `mining.*`, `agent.llm`). LLMs fill three roles (proposer, critic, analyst), each with a mock; code decides every verdict. New read-only diagnostics (`src/data/survivorship.py`, `src/eval/diagnostics.py`, `src/eval/walkforward.py`, `src/mining/placebo.py`) write JSON next to existing outputs; `src/forward.py` records monthly targets after the holdout is opened.

**Tech Stack:** Python 3.12, pandas 2.3, numpy, scipy, statsmodels, typer, streamlit, existing anthropic/openai wrappers. No new dependency.

**Spec:** `docs/superpowers/specs/2026-11-30-factor-research-agent-design.md`

## Global Constraints

- CLAUDE.md §3 hard rules apply unchanged: no look-ahead (PITView), holdout sealed (`Read(./holdout/**)` stays denied; never run `holdout` on real data), every real-data evaluation is a ledger trial, code decides, no invented numbers, never weaken a test, human checkpoints untouched (`human_checks.yaml`, tags `prereg-v1` / `holdout-ready`, `ticker_map.csv`, `overrides.csv`), keys from env only, determinism.
- §2 and gates G0–G5 are not changed, and neither are their verdicts. Anything added after the baseline results were seen is a **diagnostic** carrying `"post_hoc": true` and the label "added after the result was seen".
- New real-data commands refuse unless `prereg.md` **at tag `prereg-v1`** contains the section names `Addendum E5`, `Addendum E6` and `Addendum E7` (use `require_prereg_section`). Everything works with `--fixture` before that.
- LLM input for every role: train-period aggregates only; no dates, tickers, prices, validation or holdout values.
- DSL unit rule (E7.2): final formula value, and the input of `rank`, `zscore`, `winsor`, `log`, must be unitless; price fields carry unit (1,0), `volume` (0,1), `ret` and constants (0,0).
- E6 values, verbatim from `prereg.md`: walk-forward candidates `static, market_only, factor_only, both`; bootstrap 6-month blocks, `evaluation.bootstrap.n` draws, seed = config seed + 601, one-sided p < 0.10; G5p = IC Newey–West t above the 95th percentile of 200 within-month permutations, seed = config seed + formula hash; 50 random formulas, seed = config seed + 701; ledger types `walkforward_methods` (period `walkforward`) and `mined_placebo`.
- Survivor-only label threshold: `research.exit_coverage_min` = 0.80 (proposed in Addendum E7; the human may change it before tagging).
- Every file write names `encoding="utf-8"` and `newline="\n"` (or `lineterminator="\n"`); CLI output must survive a redirected Windows console (`configure_stdio`).
- Statistical tests use several seeds or matched controls, never a one-draw threshold. A check that must catch a defect is first shown failing on a planted defect.
- Commit per task as `[E7] <task>` on `main`, ending with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`. Never push. Stage only this task's files (`.env.example`, `human_checks.yaml` and `runs/` carry the human's uncommitted state).

## Execution loop (how this plan is run to the end in one go)

1. Take the first unticked E7 task in `PROGRESS.md`. Write its tests first on the fixture, see them fail on an assertion (not an import error: add a stub first when the module is new), implement, run `uv run ruff check . && uv run pytest -q` until green, tick the task with the date and a one-line note, commit, continue with the next task without asking.
2. Ambiguity → choose the option least likely to flatter results, log it in `QUESTIONS.md` (next free R number), continue.
3. State lives in files (`PROGRESS.md`, this plan's checkboxes, git log). After a context loss the single instruction "do the next unticked E7 task in PROGRESS.md until all are ticked" resumes the loop.
4. Stop only when every task is ticked and Task 16 has passed, or at a human-owned step; then say in one message exactly what the human must do.
5. Real-data trial budget for the whole loop: one baseline pair (only because the config hash changes), one `research` session, at most one `mine confirm`, one walk-forward, one random-placebo set. Debug only with `--fixture`.

## Review Focus

1. **No formula passes G5** (the likely real outcome) → `research` still finishes: confirm is `skipped` with a reason, the report renders and says none passed (Task 10, Task 11).
2. **Crash or Ctrl+C mid-round, then `--resume`** → no duplicate ledger rows, completed rounds are not repeated (Task 10).
3. **Mining sessions on disk from before the unit rule** (fixture stores hold `rank(adj_close)` evaluations) → a formula that is invalid under the current rule can never be a passer or reach confirm (Task 3).
4. **Forward `record` with partial or empty price data** (network failure, a current member with no Yahoo history) → refuses and writes nothing when fewer than `universe.min_eligible` names are priced; never a half-written month (Task 12).
5. **Redirected or cp1252 console** → `research` and `forward` print Thai/English without `UnicodeEncodeError` (Task 10 and Task 12, subprocess tests like `tests/test_cli_stdio.py`).

---

### Task 1: Prereg addendum drafts, PROGRESS section, guard helper

**Files:** Modify `prereg.md`, `PROGRESS.md`, `QUESTIONS.md`, `src/checkpoints.py`. Test: `tests/test_checkpoints.py`.

**Interfaces:** Produces `require_prereg_sections(root, sections: tuple[str, ...], tag: str = PREREG_TAG) -> None` (raises `CheckpointError` naming every missing section); section names `Addendum E5`, `Addendum E6`, `Addendum E7`.

- [ ] Step 1: test `test_require_prereg_sections_names_every_missing_one(clean_repo)`: commit a `prereg.md` containing only `## Addendum E5`, tag `prereg-v1`; `require_prereg_sections(repo, ("Addendum E5", "Addendum E6", "Addendum E7"))` raises with both `Addendum E6` and `Addendum E7` in the message; after committing all three and moving the tag it returns `None`; an untagged edit does not count.
- [ ] Step 2: run it, expect an assertion failure against a stub that returns `None`.
- [ ] Step 3: implement on top of `require_prereg_section`.
- [ ] Step 4: `prereg.md` — in the draft "Addendum E5" replace the **Fields** bullet with the unit rule from Global Constraints and add "the causality check also requires restatement invariance (values at T unchanged when each stock's whole price and volume history is rescaled by a per-stock constant)". Append "## Addendum E7 (draft — needs human approval and re-tag)" with: E7.1 survivorship diagnostics (`exit_coverage` = exits priced at their last member month-end / all exits, dev dates only; label "not testable on this data" beside G1 and G5 when `exit_coverage` < 0.80; reporting only, gates unchanged); E7.2 unit rule; E7.3 research loop (critic may only veto before evaluation; a vetoed formula never touches data and is not a trial; analyst sees train aggregates only; next family by fixed rule; near miss = exactly one G5 check unmet; budgets from `mining:`); E7.4 post hoc diagnostics (PSR of method minus static, Sharpe the DSR leg requires, distinct-trial count; `open --mode baseline` reuses the latest pair when config hash and snapshot are unchanged); E7.5 forward test (after `holdout/.lock` only; never gated; append-only forward ledger). State that nothing in §2 or gates G0–G5 changes.
- [ ] Step 5: `PROGRESS.md` — add "### E7 · Factor Research Agent" with one checkbox per task of this plan (Tasks 1–16) and the human steps H1 (approve + `git tag -f prereg-v1`, optional key / ticker map / WIKI yes-no) and H2 (holdout, push). `QUESTIONS.md` — add "Q10. Approve Addendum E7 and the revised E5 (please decide)".
- [ ] Step 6: full checks, tick, commit `[E7] prereg addendum drafts, progress section, section guard`.

### Task 2: Config `research:`

**Files:** Modify `src/config.py`, `config/experiment.yaml`, `config/fixture.yaml`. Test: `tests/test_config.py`.

**Interfaces:** Produces `cfg.research` (`ResearchCfg`): `rounds: int`, `families: tuple[str, ...]`, `family_rest_after: int`, `exit_coverage_min: float`, `wf_min_selection_years: int`, `placebo_permutations: int`, `random_formulas: int`. Real values: `3, [reversal, trend, volatility, liquidity, range, other], 2, 0.80, 5, 200, 50`. Fixture: `2, same list, 2, 0.80, 1, 50, 10`.

- [ ] Step 1: tests `test_research_config_loads` (assert the real values above), `test_research_unknown_key_is_an_error`.
- [ ] Step 2–4: fail, implement, pass. Replace `mining.mock_expressions` — real: `["-ts_sum(ret, 21)", "-ts_std(ret, 21) / ts_std(ret, 252)", "volume / ts_mean(volume, 63)", "(adj_close - ts_min(adj_low, 252)) / (ts_max(adj_high, 252) - ts_min(adj_low, 252))", "-ts_corr(ret, volume, 63)"]`; fixture: `["-ts_sum(ret, 21)", "ts_std(volume, 10) / ts_mean(volume, 63)", "rank(adj_close)", "-ts_mean(ret, 5)", "delta(volume, 5) / ts_mean(volume, 63)", "ts_rank(adj_high, 20)", "-ts_corr(ret, volume, 63)", "ts_sum(ret, 21)"]` (one level formula stays in the fixture to exercise the rejection).
- [ ] Step 5: commit `[E7] config research section; unitless mock formulas`.

### Task 3: DSL unit rule

**Files:** Modify `src/mining/dsl.py`, `src/mining/store.py`, `src/mining/miner.py` (`FIELD_HELP`, `rules`). Test: `tests/test_mining_dsl.py`, `tests/test_mining_miner.py`, `tests/test_mining_confirm.py`.

**Interfaces:** Produces `unit(node: Node) -> tuple[int, int]` (raises `DSLError`); `validate` calls it. `passed(paths, snapshot_id)` drops rows whose `expr` no longer passes `parse` + `validate` (needs `cfg.mining`: new signature `passed(paths, snapshot_id, mcfg=None)`, filter applied when `mcfg` is given; `freeze_shortlist`, `evaluate_expressions`, `mine report` pass `cfg.mining`).

Unit algebra: field `adj_*` (1,0); `volume` (0,1); `ret`, const (0,0); `add/sub` need equal units; `mul` adds, `div` subtracts; `neg abs delay delta ts_mean ts_min ts_max ts_sum ts_std` keep the unit of their first argument; `ts_rank ts_zscore ts_corr sign` return (0,0) for any input; `log rank zscore winsor` require (0,0) and return (0,0); the whole formula must be (0,0).

- [ ] Step 1: tests.
```python
@pytest.mark.parametrize("expr", ["-ts_sum(ret, 21)", "adj_close / delay(adj_close, 21) - 1",
    "volume / ts_mean(volume, 63)", "ts_rank(adj_high, 20)", "-ts_corr(adj_close, volume, 63)",
    "(adj_close - ts_min(adj_low, 252)) / (ts_max(adj_high, 252) - ts_min(adj_low, 252))",
    "rank(adj_close / ts_mean(adj_close, 50))", "sign(delta(adj_close, 5))", "log(adj_high / adj_low)",
    "adj_close * volume / ts_mean(adj_close * volume, 20)"])
def test_unitless_formulas_are_valid(expr, fx_cfg): validate(parse(expr), fx_cfg.mining)

@pytest.mark.parametrize("expr", ["rank(adj_close)", "adj_close", "volume", "-ts_std(volume, 10)",
    "adj_close + 1", "adj_close + volume", "log(adj_close)", "rank(volume) - rank(ts_mean(volume, 63))",
    "adj_close * volume", "zscore(delta(adj_close, 5))", "winsor(adj_close, 0.05)"])
def test_level_formulas_are_rejected(expr, fx_cfg):
    with pytest.raises(DSLError, match="unit"): validate(parse(expr), fx_cfg.mining)
```
`test_old_level_passer_is_not_a_passer_anymore`: write a `candidates.csv` row with `expr="rank(adj_close)"`, `status="evaluated"`, `g5_pass=True`; `passed(paths, snap, fx_cfg.mining)` is empty and `freeze_shortlist` raises `MiningError`. `test_miner_input_states_the_unit_rule`: `"unitless"` appears in `build_miner_input(...)["language"]["rules"]`.
- [ ] Step 2: fail (stub `unit` returning (0,0)); Step 3: implement; Step 4: pass. Existing tests that used a level formula as a *valid* example switch to the unitless equivalent with the same intent; list each change in `QUESTIONS.md` (R25) — the assertions themselves stay.
- [ ] Step 5: commit `[E7] DSL unit rule: price and volume levels only inside same-stock ratios`.

### Task 4: Restatement invariance check

**Files:** Modify `src/mining/evaluate.py`, `src/mining/score.py`. Test: `tests/test_mining_evaluate.py`.

**Interfaces:** Produces `restatement_ok(panel, node: Node, ids_by_t: dict, ts: list, n: int, seed: int) -> bool`: at `n` seeded dates, multiply every price field of each stock by `2.0 ** k_i` and `volume` by `2.0 ** m_i` (`k_i, m_i` integers in −3..3, independent per stock, whole history), recompute `factor_at`, require the same NaN pattern and `np.allclose(rtol=1e-9, atol=0)`. `score_candidate(...)["causality"]` becomes `causality_ok(...) and restatement_ok(...)`.

- [ ] Step 1: tests `test_restatement_check_fails_on_a_level_formula(tiny)` — `restatement_ok(panel, parse("rank(adj_close)"), ...)` is `False` and `parse("adj_close * volume")` is `False` (nodes built without `validate`); `test_restatement_check_passes_unitless(tiny)` over the valid list of Task 3 → all `True`; `test_score_reports_false_when_restatement_fails` (monkeypatch `restatement_ok` → `False`, `score_candidate(...)["causality"] is False`).
- [ ] Step 2: fail against a stub returning `True` (the first test must be red for the right reason); Step 3–4: implement, pass.
- [ ] Step 5: commit `[E7] restatement invariance check (fails on a planted level formula)`.

### Task 5: Survivorship diagnostics and testability label

**Files:** Create `src/data/survivorship.py`. Modify `run_lab.py` (`build` calls it after coverage), `src/app_model.py` (`banners`). Test: `tests/test_survivorship.py`.

**Interfaces:** Produces
- `exit_table(universe: pd.DataFrame, dev_end) -> pd.DataFrame` columns `id, last_member_date, priced_at_exit` — one row per member at month-end t that is not a member at the next universe month-end (both ≤ `dev_end`);
- `build_survivorship(cfg, paths) -> dict` writing `reports/survivorship.json`: `last_date, exits, exits_priced, exit_coverage, terminated, by_period: {train: {...}, validation: {...}}, survivor_only (exit_coverage < cfg.research.exit_coverage_min), ew_minus_spy_cagr: {train, validation} | None, stress_equals_base: bool | None` (the last two read the latest baseline pair via `latest_pair`; `None` when no pair);
- `testability(summary: dict | None) -> dict` → `{"G1": str | None, "G5": str | None}`; label text when `survivor_only`: `"ทดสอบไม่ได้บนข้อมูลนี้: ขาดราคาของหุ้นที่ออกจากดัชนี ความเอียงสวนทางกับ Q5−Q1"`.

- [ ] Step 1: tests `test_exit_coverage_matches_hand_count(fx_built, fx_cfg)` (recount exits straight from `universe.parquet` with a groupby written in the test; equal `exits`, `exits_priced`, ratio); `test_no_holdout_dates_in_survivorship(fx_built, fx_cfg)` (`last_date` < `fx_cfg.holdout_start`, file text has no date ≥ holdout start); `test_label_only_when_below_threshold` (`testability({"survivor_only": True})["G1"]` contains "ทดสอบไม่ได้"; `False` → `None`; `None` → both `None`); `test_banner_added_when_survivor_only`.
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] survivorship diagnostics and testability label`.

### Task 6: Post hoc diagnostics, E6.3 reporting, baseline reuse

**Files:** Create `src/eval/diagnostics.py`. Modify `src/eval/robust.py` (`mean_test`), `src/runs.py` (`write_gates_report`, `reusable_pair`), `run_lab.py` (`gates` and `open --mode baseline` use them; `--force`). Test: `tests/test_diagnostics.py`, `tests/test_open_launcher.py`.

**Interfaces:** Produces
- `mean_test(x, block: int, n_boot: int, seed: int) -> dict` (`mean, p_one_sided, ci90, n_boot`; centred circular block bootstrap, same convention as `_p_and_ci`);
- `write_gates_report(cfg, paths, tr: dict, va: dict) -> tuple[Path, dict]` (the body of today's `gates` command, moved; also writes diagnostics);
- `reusable_pair(paths, cfg) -> tuple[dict, dict] | None` (latest valid pair whose `config_hash == config_hash(cfg)` and `snapshot_id` matches);
- `posthoc(cfg, paths, tr: dict, va: dict) -> dict` written to `<validation run>/diagnostics_posthoc.json`: `post_hoc: True`, `label`, per period and dynamic method `psr_active_vs_static` (`dsr_for_series(excess_m − excess_static, 1, nan)["dsr"]`), per period `required_sharpe_m_for_dsr` (root of the DSR formula at `gates.dsr_min` using the static series' T, skew, kurtosis and that period's `sr_star`), `ew_sharpe_m`, `n_trials_raw`, `n_trials_distinct` (unique `config_hash, experiment_type, params_json, method` among the period's ledger rows), `min_detectable_ic: {mom, lv}` = `2 * std(ic, ddof=1) / sqrt(n)`, `dsr_by_family` (N = rows of the same `experiment_type`).

- [ ] Step 1: tests `test_mean_test_matches_known_cases` (constant positive series → p 0.0; zero-mean symmetric series over 100 seeds → mean p within 0.1 of 0.5); `test_psr_active_equals_direct_formula` (hand-built monthly series); `test_required_sharpe_reproduces_threshold` (plugging the returned Sharpe into `deflated_sharpe` gives 0.95 ± 1e-6); `test_distinct_trials_counts_reruns_once` (two identical baseline runs → raw 14, distinct 7); `test_baseline_mode_reuses_an_existing_pair` (second `open --mode baseline --yes --no-app` on the fixture root adds no ledger row; with `--force` it adds 14); `test_posthoc_file_is_labelled` (`post_hoc is True`).
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] post hoc diagnostics, E6.3 reporting, baseline reuse`.

### Task 7: Walk-forward choice of method (E6.1, gate WF)

**Files:** Create `src/eval/walkforward.py`. Modify `src/gates.py` (`wf_gate`), `run_lab.py` (`walkforward` command). Test: `tests/test_walkforward.py`.

**Interfaces:** Produces
- `folds(months: pd.DatetimeIndex, min_selection_years: int) -> list[tuple[int, pd.DatetimeIndex, pd.DatetimeIndex]]` (`test_year`, selection months = holding months dated in years ≤ `test_year − 1`, test months = those dated in `test_year`; first fold when at least `min_selection_years` distinct earlier years exist);
- `walk_forward(cfg, paths, tr: dict, va: dict) -> dict` reading both runs' `monthly_returns.parquet` (base cost, base haircut, column `excess`): `chosen` per year (best net Sharpe so far; ties in the order `static, market_only, factor_only, both`), `diff` series vs `static`, `mean_diff`, `p_one_sided` (`mean_test`, seed `cfg.seed + 601`), `halves` (first `ceil(n/2)` test years, the rest), `single: {market_only, factor_only}` (same procedure with candidates `{static, m}`), `gate`; writes `runs/walkforward/<train_run_id>__<validation_run_id>/result.json` and one ledger row (`experiment_type=walkforward_methods`, `period=walkforward`, `net_sharpe_m = sharpe(diff)`); a second call for the same pair returns the stored result and writes nothing;
- `wf_gate(cfg, res: dict) -> dict` (`mean_diff > 0`; `p_one_sided < cfg.gates.p_timing`; both halves > 0).

- [ ] Step 1: tests `test_selection_never_uses_the_test_year` (synthetic monthly table where `both` wins only in the test year → not chosen for that year); `test_tie_prefers_static`; `test_planted_winner_passes_and_noise_fails` (method with +0.5%/month over static in every month passes; over 40 seeds of pure noise at most 10 pass the gate); `test_second_call_adds_no_ledger_row`; `test_walkforward_rows_do_not_enter_train_n` (`trials_in_period(ledger, "train")` unchanged); `test_cli_walkforward_fixture`.
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] E6.1 walk-forward method choice and gate WF`.

### Task 8: Placebo controls (E6.2, gate G5p)

**Files:** Create `src/mining/placebo.py`. Modify `src/mining/confirm.py` (`freeze_shortlist` keeps only passers with a stored G5p pass), `run_lab.py` (`mine placebo`). Test: `tests/test_mining_placebo.py`.

**Interfaces:** Produces
- `permutation_placebo(ctx, values: dict, n: int, seed: int) -> dict` (`t_obs, t_p95, n, pass`): per permutation shuffle the values across the members at each T independently, recompute the monthly rank IC against `ctx.fwd`, take the Newey–West t of the mean;
- `g5p_for_passers(cfg, paths, ctx) -> list[dict]` writing `runs/mining_placebo/<snapshot>/perm_<hash>.json` once per formula and one `mined_placebo` ledger row each (no Sharpe);
- `random_formulas(cfg, n: int, seed: int) -> list[str]` — typed random grammar that is unitless by construction, every item passes `validate`, distinct `ast_hash`;
- `random_placebo(cfg, paths, ctx) -> dict` (`n, n_g5_pass, pass_rate`, rows) scored with `score_candidate` + `g5_gate` (DSR with N = number of random formulas, V from their Sharpes), one `mined_placebo` ledger row each, stored at `runs/mining_placebo/<snapshot>/random.json`; a second call returns the stored result;
- `g5p_pass(paths, snapshot_id, h: str) -> bool | None`.

- [ ] Step 1: tests on the planted fixture (`make_synthetic(planted="reversal")`): `test_planted_signal_beats_its_permutations` (`-ts_sum(ret, 21)` → `pass is True`); `test_random_values_fail_g5p_at_about_the_nominal_rate` (40 seeds of iid normal values per stock-month in place of a formula → at most 6 pass; a matched null, not random formulas, because the fixture market has planted effects); `test_permutation_placebo_is_reproducible` (same seed → identical dict); `test_random_formulas_are_valid_distinct_and_seeded`; `test_placebo_rows_do_not_enter_g5_n` (`trials_matching(ledger, "train", "mined_factor")[0]` unchanged); `test_shortlist_needs_g5p` (a G5 passer without a G5p pass is not frozen; `MiningError` text names G5p).
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] E6.2 placebo controls and gate G5p`.

### Task 9: Research roles (proposer family, critic, analyst, direction rule)

**Files:** Create `src/research/__init__.py`, `src/research/roles.py`, `schemas/critic_review.schema.json`, `schemas/lesson.schema.json`. Modify `schemas/factor_proposal.schema.json` (optional `family` enum), `src/mining/store.py` (`CANDIDATE_COLS` + `family`), `src/mining/pipeline.py` (carry `family`), `src/mining/miner.py` (`build_miner_input(hist, cfg, focus_family=None, lessons="", near_misses=())`). Test: `tests/test_research_roles.py`.

**Interfaces:** Produces
- `near_miss(row: dict) -> bool` (evaluated, not `g5_pass`, exactly one item in `g5_reasons.split("; ")`);
- `next_family(hist: pd.DataFrame, cfg) -> str` — a family is rested when its last `family_rest_after` rounds produced no pass and no near miss; among the others the least tried wins, ties in `cfg.research.families` order; if all are rested, the least tried overall;
- `MockCritic().review(items, tried: set[str], cfg, max_usd) -> tuple[list[dict], float]` (veto only when `canonical(parse(expr))` is in `tried`; unparsable formulas are **not** vetoed); `LLMCritic(agent)` same signature via `ask_json` (an unreadable reply vetoes nothing and its cost still counts); verdict items `{"index": int, "veto": bool, "reason": str}`;
- `MockAnalyst().summarize(round_rows, lessons: str, cfg, max_usd) -> tuple[str, float]` (deterministic sentence built from counts and the most common unmet check); `LLMAnalyst(agent)` same signature; `clean_lesson(text) -> str` raises `ProposalError` on a date (`\d{4}-\d{2}`), a token of 1–5 capitals followed by a price-like number, or length > 600;
- `get_roles(cfg, checks, provider=None, load_env=True) -> Roles` (`miner, critic, analyst, mock: bool, why: str`), all mock when `resolve_provider` says mock.

- [ ] Step 1: tests `test_near_miss_counts_unmet_checks`; `test_next_family_prefers_least_tried_then_config_order`; `test_family_without_near_miss_is_rested`; `test_mock_critic_vetoes_only_duplicates`; `test_unreadable_critic_reply_vetoes_nothing` (fake client returning `"not json"` → no veto, cost > 0); `test_lesson_with_a_date_or_ticker_is_refused`; `test_role_inputs_have_no_dates_or_tickers` (regex over the JSON given to critic and analyst, as `tests/test_mining_miner.py` does for the miner); `test_family_survives_the_store_round_trip`.
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] research roles: critic, analyst, family direction`.

### Task 10: Research loop (step machine, resume, CLI, launcher)

**Files:** Create `src/research/loop.py`. Modify `run_lab.py` (`research` command, `_guard_research`, `open` modes `research` = 4 and `demo` using it), `start_lab.bat` (comment line), `tests/test_open_launcher.py`. Test: `tests/test_research_loop.py`.

**Interfaces:** Consumes Tasks 5–9. Produces
- `STEPS = ("data_check", "baseline", "mine", "placebo", "confirm", "walkforward", "report")`;
- `run_research(cfg, paths, checks: dict, provider: str | None = None, rounds: int | None = None, resume: str | None = None, log=print, roles=None) -> Path` → `runs/research/<session_id>/` holding `state.json` (`session_id, created_utc, config_hash, snapshot_id, provider, mock, mining_session, rounds_done, steps: {name: {status: done|skipped|failed, at, detail}}`), `trace.jsonl` (one JSON object per event: round, role, formula, verdict, reason), `lessons.md`, `report.md` (Task 11);
- `ResearchError`; `latest_unfinished(paths) -> Path | None`.

Step behaviour: `data_check` (panel present, `build_survivorship`); `baseline` (`reusable_pair` else `run_backtest` train + validation, then `write_gates_report`); `mine` (per round: `next_family` → proposer → critic → `evaluate_expressions` on the non-vetoed items in one mining-store session → analyst → append `lessons.md`; `rounds_done` saved after each round; same budget stops as `run_mining`); `placebo` (`g5p_for_passers`, `random_placebo`); `confirm` (`confirm()`; `skipped` with the reason when `freeze_shortlist` raises `MiningError` — no passer left after G5, the DSR at freeze time and G5p — or `ConfirmRefused`, shortlist already confirmed); `walkforward`; `report`. A step that raises is marked `failed`, the state is saved, and `ResearchError` is raised; steps already `done` or `skipped` are never run again.

- [ ] Step 1: tests (planted fixture, mock roles; the proposer is a `MockMiner`-like object passed through `roles=` with the list `["-ts_sum(ret, 21)", "-ts_mean(ret, 5)"]`, because the fixture config list contains the sign-flipped twin that drops the passer's DSR at freeze time, QUESTIONS.md R19): `test_mock_research_runs_every_step` (all seven steps `done` or `skipped`, files exist, at least one G5 pass, `confirm` done); `test_resume_adds_no_ledger_rows` (run, count ledger rows, `run_research(resume=<id>)` → same count); `test_crash_mid_round_resumes_at_the_next_round` (roles whose analyst raises in round 2 → `failed`; resume with healthy roles → round 1 not repeated: no duplicate `run_id` in the ledger); `test_no_passer_still_finishes` (default fixture without the planted signal: `confirm` is `skipped`, `report.md` exists); `test_vetoed_formula_is_traced_but_not_a_trial`; `test_real_research_refuses_without_addenda(clean_repo)` (message names the missing sections); `test_cli_research_prints_thai_through_a_pipe(fx_built)` (subprocess, stdout=PIPE, `PYTHONIOENCODING` unset, exit 0); `test_demo_mode_runs_the_research_loop`.
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] research loop: step machine, resume, CLI and launcher mode`.

### Task 11: Research report

**Files:** Create `src/research/report.py`. Test: `tests/test_research_report.py`.

**Interfaces:** Produces `REPORT_TEMPLATE` (English; sections Question, Data and survivorship, Baseline and gates, Formulas tried, Placebo, Validation confirm, Walk-forward, Post hoc diagnostics, Limitations); `report_context(cfg, paths, state: dict) -> dict` (flat `{{dotted.path}}` values read from `metrics.json` of the pair, `gates.json`, `survivorship.json`, `diagnostics_posthoc.json`, walk-forward and placebo results, confirm result); `candidates_table(rows: list[dict]) -> str`; `write_report(cfg, paths, session_dir) -> Path` using `src.agent.memo.render`, `check_template` (allowed tokens: Q1–Q5, G\d, E\d+) and `check_rendered`; unresolved placeholders raise `ResearchError`.

- [ ] Step 1: tests `test_report_numbers_equal_their_source_files` (parse five rendered cells — train MOM IC mean, `exit_coverage`, number of formulas tried, G5 passes, walk-forward `mean_diff` — and compare with the files, formatted the same way); `test_template_has_no_stray_numbers`; `test_report_says_none_passed_when_none_did` (sentence "No formula passed G5" present, no placeholder left); `test_survivor_only_label_appears_in_the_report`.
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] research report rendered from result files`.

### Task 12: Forward test (E3)

**Files:** Create `src/forward.py`. Modify `src/paths.py` (`Paths.forward` = `root / "forward"`), `run_lab.py` (`forward record|score`). Test: `tests/test_forward.py`.

**Interfaces:** Produces `ForwardRefused`; `record(cfg, paths, fetcher, as_of=None, log=print) -> Path` and `score(cfg, paths, fetcher, log=print) -> pd.DataFrame`, where `fetcher(symbols: list[str], start, end) -> dict[str, pd.DataFrame]` returns frames shaped like the raw price CSVs (the CLI passes a wrapper around `download_prices` / `make_yf_downloader`; tests pass a fake built from fixture files). `record` writes `forward/<YYYY-MM>/targets.csv` (`portfolio, id, weight`; portfolios `mom`, `lv`, `static`, and `f_<hash>` per confirmed formula), `meta.json` (`as_of, created_utc, targets_sha256, n_priced`) and appends to `forward/ledger.csv` (`month, portfolio, n_names, targets_sha256, created_utc`); `score` writes `forward/scores.csv` (`month, portfolio, ret, ew_ret, spy_ret, n_months_so_far`).

Rules: refuse unless `paths.holdout_lock` exists; real data also needs the Addendum guard; members = last row of the snapshot's constituents file; signals through `compute_signals` / `factor_at` on a `Panel.from_long(..., allow_holdout=True)` view at `as_of`; refuse and write nothing when fewer than `cfg.universe.min_eligible` members are priced at `as_of`; a month already recorded is refused, never overwritten; files are written to a temp folder and renamed.

- [ ] Step 1: tests `test_record_refuses_before_the_holdout_is_opened`; `test_record_writes_targets_that_sum_to_one_per_portfolio`; `test_second_record_in_a_month_is_refused_and_changes_nothing` (file bytes equal); `test_partial_data_writes_nothing` (fetcher returning 5 symbols → `ForwardRefused`, no month folder); `test_score_matches_hand_computed_return` (two recorded months, three names); `test_forward_never_writes_the_trial_ledger` (`runs/ledger.csv` unchanged); `test_cli_forward_refusal_prints_through_a_pipe` (subprocess, stdout=PIPE, non-zero exit, readable message).
- [ ] Step 2–4: fail, implement, pass. Step 5: commit `[E7] forward test: record monthly targets, score realised returns`.

### Task 13: App — research tab, labels, post hoc panel

**Files:** Modify `src/app_model.py` (`research_view(paths) -> ResearchView`, `posthoc_table`), `src/app_text.py` (`RESEARCH_TAB = "วงจรวิจัยของ Agent"`, Thai column help), `app.py`. Test: `tests/test_app_research.py`.

**Interfaces:** Consumes `state.json`, `trace.jsonl`, `lessons.md`, `report.md`, `survivorship.json`, `diagnostics_posthoc.json`. `ResearchView`: `session: dict | None, timeline: Table, lessons: str, report_md: str, mock: bool`.

- [ ] Step 1: tests `test_every_research_cell_equals_its_source_file`; `test_app_renders_the_research_tab` (AppTest, no exception, MOCK label when mock); `test_testability_label_shown_beside_g1_and_g5`; `test_posthoc_panel_carries_the_label` (text "คิดเพิ่มหลังเห็นผล"); `test_app_without_a_research_session_says_how_to_start`.
- [ ] Step 2–4: fail, implement, pass; check in the browser with `preview_start` (`factor-lab-verify`, fixture source): no console error, tab renders. Step 5: commit `[E7] app: research tab, testability labels, post hoc panel`.

### Task 14: Ticker-map helper

**Files:** Create `src/data/tickermap.py`. Modify `run_lab.py` (`tickermap suggest`). Test: `tests/test_tickermap.py`.

**Interfaces:** Produces `suggest(cands: pd.DataFrame) -> pd.DataFrame` adding `group`: `no_gain` (`new_has_data` false or `new_history_before_date` false), `one_to_one` (exactly one candidate row on that date and it has prior history), `many` (otherwise); sorted `one_to_one`, `many`, `no_gain`; the CLI writes `data/ticker_map_suggested.csv` and never touches `ticker_map.csv`.

- [ ] Step 1: tests `test_groups_on_a_hand_built_table`; `test_cli_never_writes_ticker_map_csv`. Step 2–4: fail, implement, pass. Step 5: commit `[E7] ticker-map suggestions for the human to review`.

### Task 15: Resume package

**Files:** Rewrite `README.md` (English); create `docs/ARCHITECTURE.md` (two Mermaid diagrams: data path, agent loop), `.github/workflows/ci.yml` (uv sync, `ruff check .`, `pytest -q`), `docs/img/` screenshots from the fixture app; add `run_lab.py readme-table` (rewrites the block between `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` from the latest pair, gates, survivorship and research session); update `docs/USAGE_TH.md`, `docs/EXPLAINER_TH.md`. Test: `tests/test_readme_table.py`.

**Interfaces:** Produces `readme_results_block(cfg, paths) -> str`.

- [ ] Step 1: tests `test_readme_block_numbers_equal_metrics` (fixture pair); `test_readme_block_is_idempotent`; `test_readme_states_the_survivorship_limit_when_flagged`.
- [ ] Step 2–4: fail, implement, pass. README sections: what it is, architecture, three commands to try (`uv sync`, `start_lab.bat demo`, `start_lab.bat research`), results block, what the system deliberately does not claim, limitations, references (the ten papers of the design §4 table with links). Step 5: commit `[E7] English README, architecture, CI workflow, generated results block`.

### Task 16: Final verification and the one real run

- [ ] Step 1: `uv run ruff check . && uv run pytest -q` → all green; record the count in `PROGRESS.md`.
- [ ] Step 2: from an empty fixture root, `uv run python run_lab.py open --mode demo --no-app` → exit 0, every research step `done` or `skipped`.
- [ ] Step 3: app on the fixture source in the browser: every tab renders, no console error; save screenshots to `docs/img/`.
- [ ] Step 4: check the tag: `git show prereg-v1:prereg.md` contains all three addenda? **Yes** → `run_lab.py research` once (its `data_check` step writes `survivorship.json`; no rebuild of the panel is needed) (mock unless `agent_real_allowed` and a key exist), then `run_lab.py readme-table`. **No** → skip the real run and list it under H1 in `PROGRESS.md`.
- [ ] Step 5: tick everything, final commit `[E7] verification: suite, fixture loop, app, real research run or pending note`, then stop with one message naming the human steps (H1 if still open; H2 holdout and push).

### Optional Task 17 (only if the human said yes in H1): free delisted-price supplement

Not on the main path. Find a named public source of the WIKI Prices archive; ask before any download (file name, source, size). Go only if: daily adjusted returns correlate ≥ 0.99 with Yahoo on overlapping ids and dates, and `exit_coverage` rises. On go: write a separate prereg addendum draft (one source per id, never mixed inside a return series) for the human; on no-go: record the finding under Limitations.
