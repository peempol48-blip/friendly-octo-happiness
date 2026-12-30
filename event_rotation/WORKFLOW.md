> V3 overrides and tested scope are in V3.md and BUILD_STATUS.md. Earlier requirements remain design targets.

# Bounded execution plan / แผนบิวด์ตั้งแต่ต้นจนจบ

For V1.1 execution use the supplementary implementation contract, data onboarding, acceptance tests and YAML configs. START_CODEX.md is the authoritative single prompt.

## Flow
Historical news + prices + membership + dated relationships -> normalize and audit -> pre/post event study -> observed flow / inferred rotation -> economic mechanism evidence -> knowledge base.
New or replayed event + as-of knowledge/context -> familiar/novel check -> overlapping economic hypotheses -> calibrated conditional forecasts (or unknown) -> market confirmation and recompute -> risk/ranking -> Candidate / Wait / Abstain -> later realized outcomes -> append feedback and versioned retraining only after validation.

## Target layout
```
AGENTS.md MASTER_SPEC.md RESOURCES.md WORKFLOW.md BUILD_STATUS.md
pyproject.toml uv.lock .env.example .gitignore README.md
configs/{fixture,research}.yaml
src/rotation/{cli,data,events,context,event_study,flows,graph,knowledge,features,models,decision,replay,validation,reporting}.py
tests/{unit,integration}/
dashboard/app.py
scripts/verify.ps1
.github/workflows/ci.yml
artifacts/  # ignored generated outputs
 data/      # ignored raw and normalized vendor data
```
Use packages instead of modules if needed; preserve public CLI. Python 3.11 + uv proposed; Pandas/NumPy/SciPy/PyArrow/DuckDB/statsmodels/scikit-learn/NetworkX/Pydantic/PyYAML/exchange-calendars/Typer/Plotly/Streamlit, pytest/ruff. Pin tested versions in lockfile; optional `nlp` and `intraday` extras. Windows PowerShell-friendly commands; CPU-first.

## Gates (finish each with tests; keep going if optional data blocked)
| Gate | Implement | Acceptance evidence |
|---|---|---|
| G0 | Initialize package, config validation, CLI, CI, fixtures and schema | Clean install, smoke test, documented commands |
| G1 | Data ingestion, dedup, PIT membership/security master, session alignment, data audit | Holiday/DST/after-close cases; ticker changes; missing data fail closed; provenance manifest |
| G2 | Event study, market model, rotation proxies, event cluster bootstrap, placebo | Hand-calculated AR/CAR match; known synthetic effects detected; non-event controls; no fabricated observed flows |
| G3 | Dated relationship graph, event retrieval, hypotheses, knowledge base | Graph edge unavailable before publication; no later event/label in retrieval; supporting and contrary evidence |
| G4 | Features, labels, simple models, calibration/OOD/abstain | Exact next-bar and h-session labels; no train/test overlap; unsupported novel event returns null; baseline and challenger comparison |
| G5 | Sequential as-of replay, paper portfolio, grouped chronological and unseen-family tests | No future feature leakage; no double-counting of overlapping events; cash/weights/cost reconciliation; reproducible results |
| G6 | Dashboard, export reports, final docs and CI | One-command fixture demo; status label on every output; full test output, real-data audit or explicit BLOCKED_DATA; no claim of alpha without real OOS |

## CLI in V3 (see README for locked commands)
```powershell
uv sync --extra dev
uv run rotation run --config configs/fixture.yaml --mode fixture
uv run pytest -q
uv run ruff check .
uv run streamlit run dashboard/app.py
# After authorized inputs are available:
uv run rotation audit --config configs/research.yaml --mode research
uv run rotation run --config configs/research.yaml --mode research
```
`run` invokes ingest -> event study -> knowledge -> features -> fit/calibrate -> replay -> evaluation -> export in order. Each stage optionally rerunnable with `rotation stage NAME --config ... --mode ...` and input/output hashes. Research mode errors clearly on missing required inputs. `run` writes artifacts atomically under `artifacts/{run_id}/`, prints path and status. `verify.ps1` invokes fixture + pytest + lint, fails nonzero on failure. Offline mode after dependency installation must not require API keys or model downloads.

## Acceptance fixtures
Generate seeded daily bars for several sectors, a benchmark, dates covering multiple chronological groups, explicit event types and graph relationships; include known positive peer response, negative contagion, no response, new event family, duplicate news, future edge, after-close event, missing price, and overlapping horizons. Use enough independent clusters for exercising calibration; fixture outcomes are deliberately simulated and are not evidence of real performance. Test that changing data after a decision cannot change its earlier features/predictions (with fixed fitted model); shifting news or edge availability later prevents earlier use; event labels crossing folds are purged; unsupported probabilities are null; all cost stress returns are consistent with the same executions. Include negative/placebo controls and a deterministic rerun test.

## Required artifacts
`manifest.json`, `data_audit.json`, `events.parquet`, `event_impacts.parquet`, `rotation_evidence.parquet`, `knowledge.parquet` (or normalized tables), `predictions.parquet`, `decisions.parquet`, `trades.parquet` (paper only), `portfolio.parquet`, `validation.json`, `report.md`, dashboard. Include `mode`, `model_status`, timestamps, reference benchmark, data coverage, independent event counts, versions/hashes, and explicit limitations. BUILD_STATUS records actual commands/results not a checklist with invented passes.

## Definition of done
Software: fixture run, tests, reproducible reports and dashboard pass. Real research: all required data audits pass, chronological OOS metrics and limitations exported; can conclude inconclusive. If research sources unavailable, software can be complete while empirical validation remains BLOCKED_DATA. If models do not improve, report NOT_ESTABLISHED, not repeated search for favorable backtests. Live orders, automated paper scraping, full intraday order book, GNN/RL, Qlib integration and self-modifying online training are outside v1; do not make them blockers.

## Original implementation target
Read AGENTS.md, MASTER_SPEC.md, RESOURCES.md and WORKFLOW.md in this repo. Build the bounded v1 end-to-end following G0–G6. Use verified references and local inputs; install only necessary dependencies and respect licenses. Start with a runnable offline fixture pipeline, then run the real-data audit if eligible data are present. Implement, test, fix, document and produce the actual output artifacts. Do not stop at a plan or skeleton. No live trading, no fabricated real data or test results, no paid data purchases. Report exact blockers and negative results. Finish with the run commands, evidence of tests, artifacts, and what is empirically established versus still unknown.
