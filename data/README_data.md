# Data notes

Quirks found in the raw sources are recorded here by hand.

<!-- AUTO: written by build_panel.py; edits above the marker line are kept -->
## Build summary (auto)

- Snapshot: `20261127-e9c8ef10`, data_end 2026-11-25; constituents file `S&P 500 Historical Components & Changes (Updated).csv` (blob sha `656b033be9418db272f1903f4f8e79a2a8664e6a`).
- Tickers ever in the universe: 1021; with Yahoo prices: 706; confirmed ticker-map rows: 26; rename candidates for review: 449.
- Price status (dev window): active 607.
- Missing member-months by reason: no_yahoo_data 26906, ticker_reuse 7252, override_excluded 1440.
- Quality flags (dev window): zero_volume_gt5d 271, abs_ret_gt_50_no_split 68, low_dollar_volume 10, split_and_dividend_same_day 4, open_scale_mismatch 2.

