> V3 overrides and tested scope are in V3.md and BUILD_STATUS.md. Earlier requirements remain design targets.

# Data onboarding — strict research vs fixture

No credentials or real market dataset are shipped. V3 accepts structured local exports only.

### V3 file requirements

Copy headers from data_templates. Either write Parquet at the configured paths or explicitly change the relevant file extensions to .csv in configs/research.yaml. Keep source files under this project's data/raw. Leave optional inputs null if absent. The templates contain no observations. Do not label them as real inputs.

- Use stable string IDs and ISO timestamps with explicit offsets. All interval ends are exclusive. Use null for open-ended intervals. Every row needs a source. Include dated availability for securities. Represent SPY with security_id SPY and exclude it from membership.
- Supply raw daily prices for the XNYS core session with bar_start at open, bar_end at close and available_at from close through close + 15 minutes. Include warmup from 2015 and coverage through 2023. Inputs outside the generated calendar must be partitioned first. The current strict path rejects late bars, missing member prices, invalid actions and incomplete coverage. The provider must verify constituent history and terminal proceeds independently.
- Corporate actions use type split or dividend. Provide effective_at at the ex-date open, available_at no later than that open, split_ratio as new shares per old share and dividend in cash per post-split share. Unresolved terminal events, delisting rows or missing exits block certification. There is no assumed liquidation haircut.
- For structured events, direction is -1, 0 or 1 and severity ranges from 0 to 1. Both must be supported by contemporaneous evidence. Set missing surprise and revenue_exposure to null. Use precision_flag exact or date. For date, include source_date and source_timezone, normalize release conservatively to source-day end. Use timestamp_precision on news. Evidence IDs are pipe-separated news_id values. Store a filing as an evidence record too. Supply stable cluster IDs and separate event IDs for later updates.
- Dated edges use competitor, supplier or customer and weights from 0 to 1. A header-only edge table is acceptable for graph-free study. Flow observations use observed_fund_flow or order_flow_pressure and require consistent units and scope per ID and measure. A fund ID is never automatically attributed to its component securities.
- Copy data_templates/sources.yaml to data/raw/sources.yaml. Enter verified rights, a local file SHA-256 and license for every supplied table. Set each attestation to true only after actual review. The audit checks metadata consistency. It cannot independently verify license ownership or the truth of a source.

~~~powershell
Get-FileHash -Algorithm SHA256 -LiteralPath data/raw/events.parquet
uv run --locked --extra dev rotation audit --config configs/research.yaml --mode research
~~~

Use lower-case hex for sha256. For structured provider exports, scripts/prepare_input.py maps SEC to events, TNIC to edges and FNSPID to news_versions. Provide a YAML file with authorized, license, sha256 and rename mapping from input to normalized column names. For FNSPID also verify news_rights_resolved. The script refuses to overwrite. It cannot infer release dates, economic direction or permanent IDs. Use the resulting output hash in sources.yaml. No vendor integration was tested against real data. The source catalog in RESOURCES.md is inherited from v1; Codex must verify access, terms, data coverage and integration before use. No provider subscriptions or scraping by default.

## 1. Minimum inputs (local CSV or Parquet)
Create `data/raw/` and place the following files, or set explicit paths in configs/research.yaml. Column contracts are in MASTER_SPEC §3. CSV timestamps ISO-8601 with timezone (e.g. 2023-05-24T20:05:00Z), identifiers as strings, UTF-8, no guessed timezones. `source` is provider/record provenance, not a fabricated citation. Record raw hashes, rights, publication precision and availability assumptions in `sources.yaml`.

| File stem | Required for | Notes |
|---|---|---|
| securities | real research | stable IDs and dated ticker mapping including SPY |
| membership | full historical S&P 500 | dated effective intervals and availability, not today's list |
| sectors | rotation and caps | historical taxonomy/membership, no backfill using current sector |
| bars | all real research | regular-session raw executable open and close, volume, action basis, SPY, enough warm-up history |
| corporate_actions | full return integrity | splits, dividends, delisting/terminal proceeds; explicit audited empty table if provider certifies none in scope |
| news_versions | news-backed events | original version timestamps, source URL and usage rights; text excerpt if necessary |
| events | structured event baseline | evidence IDs link to news/filings; independently selected events, not future winner filtering |
| edges | graph research | dated evidence-backed relationships; audited empty dataset permits graph-free baseline only |
| fundamentals, context | optional | actual filing/release times, not period-end values as predictors |
| flow_observations | optional | scope, units, actual publication time; null if absent |

No full-universe certificate if membership, delistings, corporate actions or price coverage fail. Allow explicitly configured exploratory subset with separate output status, no claim of full S&P 500 coverage. `strict_research` defaults true. Record exact uncovered dates/securities. Every excluded event and row has a reason. Data sources may have incompatible security IDs: map via dated identifiers and record ambiguous matches; do not fuzzy-join tickers across corporate changes.

## 2. Source onboarding order
1. Local CSV/Parquet adapters and synthetic fixture generator (mandatory, no network).
2. Obtain permitted historical prices incl. SPY, historical membership and sector mapping, security master and actions. Candidate providers: CRSP/Norgate/Sharadar or entitled Alpaca data, preliminary public membership only after audit. See RESOURCES. Audit coverage incl. delisted names.
3. Build structured event file from SEC filing acceptance timestamps or verified issuer releases / licensed news. SEC submissions can identify filings; extraction of event semantics must be validated; do not treat every 8-K as significant or assume filing time equals earliest public announcement. FNSPID is optional pending rights and timestamp verification; import only authorized local partitions. Real-time feed not required in V1: replay historical availability.
4. Load TNIC competitor records mapped to dated IDs and genuine release date. If only year is known, choose conservative defensible release lag with explicit reconstruction flag, or exclude from strict prediction. Supplier/customer edges require separate sourced evidence.
5. Optional macro context: FRED/ALFRED vintages with publication timing, USMPD realized FOMC surprise available only after measurement. No consensus value unless contemporaneous source.
6. Optional ETF flows or entitled order-book/quote data. Flow data missing does not block daily inferred-rotation research; dashboard must say unavailable. Intraday extension requires separate data integrity and execution contract.

## 3. Adapter implementation boundaries
Mandatory: generic local schema loader, date/time normalization, provenance, fixture generation. Implement file import/mapping for structured SEC event exports, TNIC edge export and optional authorized FNSPID partitions with explicit mapping configuration; no live network connector necessary to finish V1. A provider adapter cannot assert source fidelity from schema alone. Do not promise coverage of API endpoints that were not tested; optional API integration must be documented as not tested if no credentials. Keep raw data immutable and ignored by git. Secrets only in local environment, never committed.

## 4. Audit checklist
Schema/types, PK and effective intervals; UTC and source precision; availability no earlier than defensible public release; event version and cluster dedup; membership/sector interval consistency; trading calendar incl. holidays/DST/early closes; valid OHLC and nonnegative volume; action-adjustment consistency; benchmark alignment; warm-up and outcome coverage; missing/delisted terminal returns; original vs revised news; data rights and provenance; sample sizes by year/family/regime. Emit `data_audit.json` with checks, counts, status, source and remediation. Required missing inputs -> exit 3 BLOCKED_DATA. Optional missing -> explicit warning and null fields. Never auto-create fake real rows.

## 5. What can run without data?
After installing the pinned dependencies, fixture mode can validate algorithms, UI, temporal logic, execution ledger and reproducibility without paid services. Fixture output is synthetic. Actual historical news and market reactions, model calibration, real capital flows and predictive alpha cannot be established from fixtures. A complete research report may conclude no usable signal even with complete real data.
