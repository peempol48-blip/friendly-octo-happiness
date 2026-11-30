# S&P 500 Factor Lab

> **ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น** — the current snapshot prices 49% (2001) to 81% (2018) of
> members in the worst month of each year (`reports/coverage_report.html`), because free data omits most
> delisted stocks. Every conclusion applies only to stocks with data.

Stock-level factor research on point-in-time S&P 500 members. Each month-end it ranks stocks by
**Momentum** (12-1) and **Low Volatility** (63 days). It holds the top quintile of each factor as two
sleeves and mixes them four ways (static, market state, relative factor strength, both). Code decides
whether anything works, through pre-registered gates. A one-experiment agent demo changes one rule.
The research spec is locked in [CLAUDE.md §2](CLAUDE.md) and [prereg.md](prereg.md).

## Quick start

**One entry point on Windows:** double-click `start_lab.bat` in the project folder (or run it from a terminal).
It asks which of three things to do, runs the steps, prints the run IDs, and opens the web app:

| Choice | Command it runs | What it does |
|---|---|---|
| 1 | `uv run python run_lab.py open --mode view` | Opens the latest real train/validation results. Reads only. |
| 2 | `uv run python run_lab.py open --mode demo` | Synthetic market from scratch: fetch, build, backtests, gates, mock agent (no network, `runs_fixture/`). |
| 3 | `uv run python run_lab.py open --mode baseline` | New real train + validation baseline from the pinned snapshot, then gates. Asks first: every run is a ledger trial. Refuses until the human checkpoints hold. |

`start_lab.bat view`, `start_lab.bat demo` and `start_lab.bat baseline` skip the menu. The app starts on the first
free port from 8502.

```powershell
uv sync                                   # Python 3.12, pinned deps (uv.lock)
uv run pytest -q                          # offline tests on the synthetic market
uv run python run_lab.py --help
```

Offline demo on the synthetic market (no network, writes only to `runs_fixture/`):

```powershell
uv run python run_lab.py fetch --fixture
uv run python run_lab.py build --fixture
uv run python run_lab.py backtest --period train --fixture
uv run python run_lab.py backtest --period validation --fixture
uv run python run_lab.py gates --latest --fixture
uv run python run_lab.py agent --fixture
uv run streamlit run app.py               # choose "Fixture" in the sidebar
```

Real data:

```powershell
uv run python run_lab.py fetch            # done: snapshot 20261127-e9c8ef10 is pinned in config/experiment.yaml
uv run python run_lab.py build            # done: data/processed/, reports/coverage_report.html
uv run python run_lab.py handtrace --date 2010-12-31 --n 3
uv run python run_lab.py breakdown        # by_year.csv per run (results per calendar year); reads run files only, not a trial
# after the human checkpoints below:
uv run python run_lab.py backtest --period train
uv run python run_lab.py backtest --period validation
uv run python run_lab.py gates --latest
uv run python run_lab.py agent
uv run streamlit run app.py
```

## Human checkpoints

`human_checks.yaml` is edited only by the human. Real-data `backtest`, `gates` and `agent` refuse to run
until `prereg_approved`, `ticker_map_confirmed` and `coverage_accepted` are all `true` **and** git tag
`prereg-v1` exists.

1. **Pre-registration:** check the CONFIRM items at the top of `prereg.md` against the Master Spec, set
   `prereg_approved: true`, commit, then `git tag prereg-v1`.
2. **Data:** read `reports/coverage_report.html`, copy confirmed renames from
   `data/ticker_map_candidates.csv` (most rows are index swaps, not renames) to `data/ticker_map.csv`
   (columns `old,new,date,note`). Check the **Suspect series** section of the coverage report: members whose
   Yahoo series trades far too little to be the S&P 500 company (11 in the current snapshot, e.g. GR is not
   Goodrich). Copy the rows you confirm from `data/overrides_suggested.csv` to `data/overrides.csv`
   (`exclude` rows drop the whole series). Re-run `build`, then set `ticker_map_confirmed` and
   `coverage_accepted`.
3. **Optional:** recompute the three stocks in `reports/hand_trace/2010-12-31/` (see its
   `INSTRUCTIONS.md`) and set `hand_trace_verified`. To let the agent call a real LLM instead of the
   mock, set `agent_real_allowed: true` and put the key in `.env` (see `.env.example`):
   `ANTHROPIC_API_KEY` for Claude, `OPENAI_API_KEY` for GPT. Choose with `agent.provider` in the config or
   `run_lab.py agent --provider anthropic|openai|mock`.
4. **Holdout (once):** copy `docs/holdout_plan.example.md` to `holdout_plan.md`, fill it in, commit,
   `git tag holdout-ready`, then run `uv run python run_lab.py holdout --plan holdout_plan.md` at a
   terminal. It asks you to type the first 8 hex characters of the plan's sha256 and refuses a second run.

## Agent LLM providers

| Provider | Proposer (config key) | Reviewer (config key) | Key in `.env` | API |
|---|---|---|---|---|
| `anthropic` (Claude) | `agent.model` = `claude-sonnet-5-5` | `agent.reviewer_model` = `claude-haiku-5-5` | `ANTHROPIC_API_KEY` | Messages API, JSON-schema output |
| `openai` (GPT) | `agent.openai_model` = `gpt-6.2-sol` | `agent.openai_reviewer_model` = `gpt-6-luna` | `OPENAI_API_KEY` | Responses API, strict JSON-schema output |
| `mock` | config `demo_default` | rule-based | none | no network |

The mock is used whenever `agent_real_allowed` is false or the chosen provider's key is missing, and the
CLI and app say why. Both real providers get the same input (aggregated tables, no tickers or dates), must
return a proposal that passes `schemas/proposal.schema.json` (2 retries), and stop if one call would cost
more than `agent.max_usd_per_call`. The reviewer comes from the same provider, can only veto, and an
unreadable or refused review counts as a veto.

A Thai step-by-step guide is in [docs/USAGE_TH.md](docs/USAGE_TH.md); what every part and number means, and which
parts use real or simulated data, is in [docs/EXPLAINER_TH.md](docs/EXPLAINER_TH.md) (also in the app's Overview and glossary tabs).

## AI factor mining (extension E5)

An LLM (Claude or GPT, or a mock) proposes stock-ranking formulas in a restricted, backward-looking formula
language (`src/mining/dsl.py`); the lab computes each one point-in-time on train and judges it with gate G5.
Every formula is a ledger trial, so the DSR gets stricter with every try. G5 passers are frozen as a shortlist
(by hash) and confirmed once on validation; Alphalens reports use the lab's own forward returns.

```
run_lab.py mine run --provider anthropic|openai|mock [--rounds N] [--fixture]
run_lab.py mine eval --expr "-ts_sum(ret, 21)" [--fixture]
run_lab.py mine confirm [--fixture]        # once per frozen shortlist
run_lab.py mine report [--expr ...] [--fixture]
```

Real-data mining refuses until `prereg.md` at tag `prereg-v1` contains the section "Addendum E5" (a draft is
in `prereg.md`; QUESTIONS.md Q8) and `build` has been re-run to add `adj_high`/`adj_low`. Outputs:
`runs/mining/<session>/`, `runs/mining_confirm/<hash>/`, `runs/mining_reports/<hash>/`; app tab
"AI หาสูตรใหม่".

## Where the signals come from

Every formula comes from the locked spec (`CLAUDE.md` §2, `prereg.md`), which mirrors the human's Master Spec.
The lab is **based on** these papers but does **not replicate** them, so its numbers are not comparable one to one.

| Part | Paper | Same as the paper | Different from the paper |
|---|---|---|---|
| Momentum | Jegadeesh & Titman (1993) | past winners keep winning | paper: NYSE/AMEX, 3–12 month formation, deciles, long–short; here: 12-1 month return, S&P 500, quintiles, long-only Q5 |
| Low Vol | Blitz & van Vliet (2007) | low-volatility stocks earn more per unit of risk than expected | paper: 3-year volatility of weekly returns; here: 63-day daily volatility (the project's own choice per the spec). Frazzini & Pedersen (2014) is related but uses beta and is not used |
| Market state (RQ2) | Daniel & Moskowitz (2016) | momentum crashes after bear markets with high volatility | paper: bear = negative past 24-month market return; here: index below SMA200, stress = 21-day vol percentile ≥ 80 over the prior 756 days |
| Factor-strength weights | Shu & Mulvey (2024) | weight factors by their own state | the paper's 17-feature table (`docs/literature_mapping.md`) has not been supplied; only RS63 and ActiveDD21 are used |
| t-stats, DSR | Newey & West (1987); Bailey & López de Prado (2014) | formulas as published | DSR's N counts every ledger trial |
| French momentum | Ken French data library | diagnostic correlation only | never gated; value-weighted, so a low correlation is expected |

E5 formulas are proposed by the LLM, not taken from papers. The approach follows AlphaAgent (arXiv 2502.16789)
and QuantaAlpha. The operator set follows the common "101 Formulaic Alphas" (Kakushadze 2016) / Qlib style. The planted
fixture signal (`-ts_sum(ret, 21)`, short-term reversal) exists only to test that the miner can find a real signal.
The paper details above are summarised from general knowledge; check the originals before citing them.

## What each gate means

| Gate | Passes when | In plain words |
|---|---|---|
| G0 integrity | NAV identity holds daily; a re-run of the first 24 rebalances gives the same targets and returns; targets sum to 1 with no NaN; the sealed holdout file is unchanged | The run is trustworthy as a computation. A failed run is invalid, hidden in the app, and still counted as a trial. |
| G1 factor works (per factor) | train: mean IC > 0 with Newey–West t ≥ 2, and Q5−Q1 > 0 with t ≥ 2; validation: mean IC > 0 | The factor ranks S&P 500 stocks usefully. |
| G3a state dependence | Momentum Q5−Q1 is higher in Up than in Down trend, one-sided block-bootstrap p < 0.05, with ≥ 24 months and ≥ 3 episodes in each, in train and in validation | Momentum's payoff really depends on the market trend. |
| G3b timing value (per dynamic method) | train: net Sharpe beats static **and** static_matched with p < 0.10; validation: both differences > 0; DSR ≥ 0.95 in both periods | Moving the weight by state adds value after costs, beyond simply holding more Momentum on average. |
| G4 agent variant | validation: net Sharpe vs the parent > 0 with p < 0.10; same sign in both halves; DSR ≥ 0.95; memo passes `check_memo`; no reviewer veto | The agent's one rule change helps. The reviewer can only veto. |
| G5 mined formula (E5, train) | IC > 0 and Q5−Q1 > 0 with Newey–West t ≥ 3; \|rank corr\| ≤ 0.7 vs MOM, LV and earlier passers; causality check; coverage ≥ 80%; DSR ≥ 0.95 over all mined trials | A new formula is a real, new signal and not luck from trying many. Confirmed once on validation. |

A G1–G4 failure is a research result, not an error. The French momentum correlation is shown as a
diagnostic and never gated.

## Banners in the app

- **ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น**: the yearly minimum priced share is below `coverage_warn` (0.90).
- **สูตรยังไม่ได้ตรวจด้วยมือ**: `hand_trace_verified` is false.
- **MOCK AGENT**: the agent proposal came from `config.agent.demo_default`, not an LLM.
- **FIXTURE**: the numbers come from the synthetic test market.
- `static_matched_*` rows are labelled as attribution benchmarks, not investable strategies.

## Layout

`src/data/` fetch, snapshot, panel build, coverage · `src/pit.py` point-in-time access ·
`src/states.py signals.py weights.py execution.py engine.py` the backtest ·
`src/eval/` metrics · `src/gates.py` · `src/agent/` the agent demo · `src/holdout.py` ·
`app.py` + `src/app_model.py` the read-only app · `runs/ledger.csv` every trial (append-only) ·
`docs/metrics_schema.md` the metrics.json fields · `QUESTIONS.md` every ruling the code makes.

## Limitations

- **Delisted prices are missing from free data.** Yahoo has no history for most companies that left
  the index, so the investable set is tilted toward survivors (priced share 49% in 2001, 81% in 2018).
  A ticker whose current Yahoo history belongs to a different company with a long history passes the
  reuse guard; the build flags the obvious cases by dollar volume (`low_dollar_volume`), but a different
  company of normal size under a reused ticker cannot be detected from prices alone.
- **Equal weight only** for sleeves and the benchmark; no market-cap weighting.
- **Flat cost model**: 7 bps per side on traded notional (sensitivity 10, 20 bps), no market impact.
- **Few stress episodes**: Down-trend and stress states are rare, and validation has few of them, so
  state contrasts are often flagged ข้อมูลไม่พอ.
- **LLM prior knowledge**: a real LLM proposer may know how these markets went; the input has no dates
  or tickers, but this cannot be ruled out.
- **static_matched is not investable**: it uses the full-period average weight and exists only to
  separate timing skill from simply holding more Momentum.
- **AI factor mining is multiple testing.** Every formula is counted in the DSR, but an LLM may still know which signals worked historically, and a G5 pass on train is not a conclusion until it is confirmed on validation and the holdout.
- The literature mapping (`docs/literature_mapping.md`) comes from the Master Spec and has not been supplied.
