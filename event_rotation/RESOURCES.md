> V3 overrides and tested scope are in V3.md and BUILD_STATUS.md. Earlier requirements remain design targets.

# Research resources and implementation map
Checked public landing pages 2026-12-13. These are references, not tested integrations. Inspect full papers and license/data access before adopting any code. Do not redistribute vendor or news content. The priority order is a proposed engineering decision, not an empirical ranking.

## A. Research papers — read first in order
| Priority | Paper / link | What to implement / limitation |
|---|---|---|
| P0 | [MacKinlay (1997), Event Studies in Economics and Finance](https://www.jstor.org/stable/2729691) | Market-model AR/CAR, estimation/event windows; descriptive event association, not automatic causal identification. |
| P0 | [Cohen & Frazzini (2008), Economic Links and Predictable Returns](https://www.aqr.com/Insights/Research/Journal-Article/Economic-Links-and-Predictable-Returns) | Dated supplier/customer graph and lagged transmission hypothesis. Historical evidence is not a guarantee today. |
| P0 | [Lang & Stulz (1992), Contagion and Competitive Intra-industry Effects of Bankruptcy Announcements](https://doi.org/10.1016/0304-405X(92)90024-R) | Opposing peer effects; test positive substitution vs negative contagion separately. Original setting is bankruptcy, not all news. |
| P0 | [Hoberg & Phillips (2016), Text-Based Network Industries and Endogenous Product Differentiation](https://doi.org/10.1086/688176) | Firm-specific competitor network using product descriptions; use dated TNIC inputs. |
| P0 | [Kolari & Pynnonen (2010), Event Study Testing with Cross-sectional Correlation of Abnormal Returns](https://academic.oup.com/rfs/article-abstract/23/11/3996/1605665) | Correlated stock outcomes and clustered-event inference; 500 stock rows are not 500 independent events. |
| P0 | [Ovadia et al. (2019), Can You Trust Your Model's Uncertainty?](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) | Shift stress tests; calibration can deteriorate under shift. |
| P0 | [Geifman & El-Yaniv (2019), SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html) | Reject option; implement simple selective prediction before deep model. |
| P1 | [Boudoukh et al., Which News Moves Stock Prices? (2013 WP)](https://www.nber.org/papers/w18725) | Distinguish information-bearing news; event extraction and news vs no-news controls. |
| P1 | [Moskowitz & Grinblatt (1999), Do Industries Explain Momentum?](https://www.aqr.com/Insights/Research/Journal-Article/Do-Industries-Explain-Momentum) | Sector momentum baseline, not a capital-transfer measurement. |
| P1 | [Coval & Stafford (2007), Asset Fire Sales (and Purchases) in Equity Markets](https://www.nber.org/papers/w11357) | Flow-induced institutional price pressure hypothesis; WP 2005. |
| P1 | [Cont, Kukanov & Stoikov (2014), The Price Impact of Order Book Events](https://arxiv.org/abs/1011.6402) | Order-flow imbalance from best quote updates; contemporaneous impact is not proof of forward alpha. |
| P1 | [Andersen et al. (2007), Real-Time Price Discovery in Global Stock, Bond and Foreign Exchange Markets](https://doi.org/10.1016/j.jinteco.2007.02.004) | Macro reaction conditional on business cycle; use context interactions. |
| P1 | [Guo et al. (2017), On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html) | Reliability curves; calibrate predictions on disjoint past observations. |
| P1 | [Bailey et al. (2017), The Probability of Backtest Overfitting](https://scholarworks.wmich.edu/math_pubs/42/) | PBO as secondary research diagnostic, record all configurations. |
| P1 | [Dong et al. (2024), FNSPID](https://arxiv.org/abs/2402.06698) | Financial news dataset, time alignment and NLP examples. Validate actual timestamps, licensing and coverage. |
| P1 | [Financial Market Effects of FOMC Communication (2025 WP)](https://www.frbsf.org/research-and-insights/publications/working-papers/2025/12/financial-market-effects-of-fomc-communication-evidence-from-a-new-event-study-database/) | Official macro event benchmark; realized surprise data must not appear before its measurement window ends. |

## B. GitHub / code reuse
| Repo | Role | Integration choice |
|---|---|---|
| [statsmodels](https://github.com/statsmodels/statsmodels) | OLS, regression, inference | Install as core dependency; write transparent event study ourselves. |
| [EventStudy Python](https://github.com/LemaireJean-Baptiste/EventStudy) | Classical event study example | Reference/compare small known examples; do not rely on it for point-in-time alignment. |
| [FinBERT](https://github.com/ProsusAI/finBERT) / [model card](https://huggingface.co/ProsusAI/finbert) | Financial sentiment | Optional pretrained inference; audit model and license, no return probabilities from sentiment. |
| [FNSPID](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) | News/price import examples | Reference only until rights resolved; repository announces maintenance stop in July 2025 and conflicting commercial-use language. |
| [sentence-transformers](https://github.com/huggingface/sentence-transformers) | Semantic retrieval | Optional; TF-IDF baseline. |
| [NetworkX](https://github.com/networkx/networkx) | Dated economic graph | Core dependency; store edges as tables. |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | TF-IDF, logistic/ridge, calibration | Core dependency; custom temporal group/purge splitter. |
| [LightGBM](https://github.com/lightgbm-org/LightGBM) | Optional nonlinear challenger | Add only after baseline. |
| [DuckDB](https://github.com/duckdb/duckdb) | Local analytics and Parquet SQL | Core dependency. |
| [Microsoft Qlib](https://github.com/microsoft/qlib) | Research pipeline and portfolio ideas | Reference only initially; custom event-time replay is primary; integration optional. |
| [OFI replication](https://github.com/sjmagill01/ofi-price-impact) | Optional example for Cont et al. | Third-party code not audited; use paper formula and independent tests. Requires data entitlement. |
| [Historical constituents CSV](https://github.com/chiqunz/sp500_historical) | Candidate preliminary membership | Audit dates, missing names and licenses; not certified PIT by default. |

## C. Data sources and budget modes
| Data | Prototype source | Upgrade / constraint |
|---|---|---|
| Company events | [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) and verified issuer releases | Filings not exhaustive news. Use acceptance time; check terms/fair access. |
| News | [FNSPID dataset](https://huggingface.co/datasets/Zihan1004/FNSPID) (research candidate, 1999–2023 reported) | [Alpaca historical news](https://docs.alpaca.markets/us/docs/historical-news-data); provider history, timestamps, originals vs updates, entitlements must be checked. |
| Market prices | User-supplied daily adjusted-return and executable open series; FNSPID prices exploratory after audit | [Alpaca bars](https://docs.alpaca.markets/us/reference/stockbars), or licensed CRSP/Norgate/Sharadar for delistings and actions. |
| Index membership | Preliminary public historical CSV, audited vs dated additions/removals | [WRDS CRSP](https://wrds-www.wharton.upenn.edu/pages/classroom/the-sp-500/), [Norgate](https://norgatedata.com/data-content-tables.php), [Sharadar](https://sharadar.com/docs/sp500); verify subscriptions and effective dates. |
| Competitor network | [Hoberg-Phillips TNIC](https://hobergphillips.tuck.dartmouth.edu/) (library states coverage 1989–2023) | Map firm IDs to securities, check actual release times and usage conditions; use SEC disclosures for sourced links. |
| Macro context | [FRED/ALFRED](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) | Vintage date alone not intraday release time. |
| Factors | [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/data_library.html) | Ex-post benchmark allowed; predictors need actual availability. |
| Macro events | [USMPD FRBSF](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/) | FOMC high-frequency reference, not a full stock panel. |
| Trade/quote pressure | Not necessary for daily v1; missing flag | [Databento schemas](https://databento.com/docs/schemas/whats-a-schema) MBP-1 or MBO; or entitled consolidated quotes/trades. OFI requires quote sizes/updates. |
| Fund flows | Optional local ETF shares/NAV/creation-redemption series | Obtain provider or issuer histories with publication dates. Not assumed available for free. |

**Mode 1 (offline):** synthetic fixtures, zero data-provider cost, validates software only. **Mode 2 (research):** local permitted datasets, verified timestamps/membership/corporate actions, daily-first. **Mode 3 (extended):** paid or institutionally entitled full market/news/flow coverage; intraday replay. No numeric price estimates without quotes and user budget. Never silently fall back from research to synthetic. No default mass scrape. FNSPID claims broad data usage rights in its notice but its README also restricts commercial code use; separately verify original news rights.

## D. Codex references
- [OpenAI Cookbook — Iterating Development Workflows with Codex](https://developers.openai.com/cookbook/examples/codex/iterating-development-workflows-with-codex)
- [ExecPlans example](https://github.com/openai/openai-cookbook/blob/main/articles/codex_exec_plans.md)
Use root AGENTS.md for persistent rules. This handoff deliberately contains a bounded plan rather than instructing Codex to research indefinitely.
