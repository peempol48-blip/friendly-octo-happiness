# metrics.json

One file per run in `runs/<run_id>/metrics.json`, validated by `schemas/metrics.schema.json`
before it is written. Missing or undefined values are `null` (never NaN). Returns are decimals,
percentiles 0–100. `sharpe_m` is the monthly Sharpe of excess returns (return − DTB3/12);
`sharpe_ann` = `sharpe_m` × √12. "Net" = after costs at `costs_bps.base` with the base haircut;
"gross" = zero costs.

| Key | Content |
|---|---|
| `run_id`, `period`, `fixture`, `actor`, `experiment`, `parent_run_id`, `config_hash`, `snapshot_id` | Run identity. `experiment.type` is `baseline` or a registry type (`hold_buffer`). |
| `period_start`, `first_month_end`, `period_end`, `n_months` | First decision date T0, first evaluated month-end, last month-end, number of monthly returns. |
| `coverage_banner` | true when the coverage banner applies. |
| `g0` | `pass`, `checks` {accounting, determinism, targets, holdout_untouched}, `notes`. |
| `factors.<mom|lv>.ic` | `mean`, `nw_t` (OLS on a constant, HAC lag 3), `icir` (mean/std × √12), `n`. |
| `factors.<f>.quintiles` | Mean forward return of Q1…Q5 (equal weight). |
| `factors.<f>.q5_q1`, `.q5_minus_ew` | Mean and Newey–West t of the monthly Q5−Q1 and Q5 − EW series. |
| `factors.<f>.skipped_months` | Months with fewer than `min_eligible` eligible names. |
| `state_table[]` | Per factor × state (4 states plus `up`, `down`): `mean`, `t`, `months`, `episodes`, `insufficient` (< 24 months or < 3 episodes). |
| `primary_contrast` | Momentum Q5−Q1, `up_mean`, `down_mean`, `diff` = Up − Down, one-sided block-bootstrap `p_one_sided`, `ci90`, months, episodes, `insufficient`. |
| `methods.<m>` | `investable`, `label`, `avg_w_mom`, `net`/`gross` {cagr, vol, sharpe_m, sharpe_ann, max_dd, mean_excess_m}, `turnover_per_rebalance`, `turnover_annual`, `cost_drag_annual`, `costs.<bps>` {net_sharpe_m, cagr}, `stress_haircut`, `break_even_bps` (+ `break_even_censored`), `quarterly` {YYYYQn: net return}, `pending_held_end`, `dsr`. |
| `methods.<m>.dsr` | `sr`, `sr_star`, `dsr`, `n_trials`, `var_sr`, `t`, `skew`, `kurtosis` (Pearson). |
| `benchmarks.ew.gross`, `benchmarks.spy` | Performance blocks for the EW eligible universe (gross) and SPY total return. |
| `both_worse_than_factor_only_quarters[]` | Quarters where Both's net return was below Factor-only's. |
| `timing_value.<dynamic>.vs_static`, `.vs_static_matched` | Net monthly Sharpe difference, one-sided paired block-bootstrap p, 90% CI. |
| `diagnostics` | `subperiods[]` (IC mean, Q5−Q1 mean, Sharpe differences per half), `french_mom_corr`, `french_n`. Never gated. |
| `dsr_inputs` | `n_trials` = ledger rows in the period; `var_sharpe` = variance of their net monthly Sharpe. |
| `vs_parent` (agent runs) | `method`, `diff`, `diff_ann`, `p_one_sided`, `ci90`, `halves` (Sharpe difference per validation half). |
