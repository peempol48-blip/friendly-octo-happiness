# Architecture

Two views: how data becomes a verdict, and how the agent loop moves.

## Data path

```mermaid
flowchart LR
    A[Yahoo prices<br/>S&P 500 membership<br/>DTB3, French MOM] --> B[snapshot<br/>hashed raw files]
    B --> C[build]
    C --> D[panel_dev<br/>dates up to 2018]
    C --> E[holdout panel<br/>sealed, hash only]
    C --> F[coverage and<br/>survivorship reports]
    D --> G[PITView<br/>as of T]
    G --> H[signals<br/>MOM, LV, mined formulas]
    H --> I[sleeves and weights<br/>4 methods]
    I --> J[execution simulator<br/>T+1 open, costs, cash]
    J --> K[metrics.json]
    K --> L[gates.py<br/>code decides]
    J --> M[ledger.csv<br/>every trial]
    L --> N[app, report, README block]
    K --> N
```

- Everything used for a decision at T is read through `PITView(as_of=T)`; a read past T raises.
- The holdout panel is written once by `build`; only `run_lab.py holdout` (human, once) may load it.
- `ledger.csv` is append-only. The deflated Sharpe counts its rows, so trying more makes passing harder.

## Agent loop

```mermaid
flowchart TD
    S0[data check] --> S1[baseline + gates<br/>re-used when config and snapshot are unchanged]
    S1 --> R{mining round}
    R --> P[proposer<br/>formula + hypothesis<br/>focus family from a fixed rule]
    P --> C[critic<br/>veto only, before testing]
    C -- vetoed --> T[trace only<br/>not a trial]
    C -- kept --> E[evaluator<br/>unit rule, compute on train, G5]
    E --> LG[ledger trial]
    E --> A[analyst<br/>one lesson from train aggregates]
    A --> R
    R -- rounds done or budget reached --> PL[placebo<br/>G5p and random formulas]
    PL --> CF[confirm<br/>shortlist frozen by hash<br/>validation once]
    CF --> WF[walk-forward<br/>gate WF]
    WF --> RP[report.md<br/>numbers from files]
```

- **Roles.** Proposer, critic and analyst can each be Claude, GPT or a mock. They see train-period
  aggregates only: no dates, tickers, prices, validation or holdout values.
- **Verdicts.** Only code passes or fails a formula. A critic veto happens before any data is touched, so a
  vetoed formula is traced but is not a trial. An unreadable critic reply vetoes nothing.
- **Resumable.** `runs/research/<session>/state.json` records each step as done, skipped or failed. A step
  that is done or skipped never runs again, so `research --resume` adds no trial for finished work.
- **Direction.** The next round's idea family is chosen by a fixed rule (least-tried first; a family with two
  dry rounds is rested), so two runs with the same inputs take the same path.

## Why the formula language has a unit rule

Free prices are back-adjusted as of the download date. A price level dated T is therefore already scaled by
every split and dividend after T, and stocks split after they rise. A formula such as `rank(adj_close)` would
sort stocks partly by their future. The language types every expression with a (price, volume) exponent and
accepts only unitless results; a second check rescales each stock's whole history and requires the formula's
values to stay the same. Ratios inside one stock (returns, price over its own average) are unaffected.

## Where results live

| What | Where |
|---|---|
| A baseline run | `runs/<run_id>/` (`metrics.json`, `gates.json`, `diagnostics_posthoc.json`, parquet tables) |
| Formulas tried | `runs/mining/<session>/candidates.csv`, `series.csv` |
| Placebo, confirm, walk-forward | `runs/mining_placebo/`, `runs/mining_confirm/`, `runs/walkforward/` |
| A research session | `runs/research/<session>/` (`state.json`, `trace.jsonl`, `lessons.md`, `report.md`) |
| Forward test | `forward/<YYYY-MM>/`, `forward/ledger.csv`, `forward/scores.csv` |
| Data reports | `reports/coverage_report.html`, `reports/survivorship.json` |
