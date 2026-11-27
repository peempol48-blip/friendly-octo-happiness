# Hand trace — 2010-12-31

Recompute each number in `summary.csv` from the `<id>_prices.csv` files with a spreadsheet.
Rows are trading days; the last row is T = 2010-12-31 (signals use data up to the close of T).

1. Open `<id>_prices.csv`. Column B = adj_close, column C = daily return = B(t)/B(t-1) - 1.
   With 253 rows, T is row 254 (row 1 is the header).
2. **MOM** = adj_close(T-21) / adj_close(T-252) - 1, i.e. `=B233/B2-1`
   (B233 is 21 trading days before T, B2 is 252 days before T).
   It needs at least 220 valid daily returns in the 252 days ending at T: `=COUNT(C3:C254)`.
3. **LV** = -STDEV.S of the last 63 daily returns: `=-STDEV.S(C192:C254)`; needs >= 55 valid.
4. **Rank**: percentile rank among the 328 names eligible for MOM (328 for LV) at T, average ties
   (pandas `rank(method="average", pct=True) * 100`). Compare with `mom_pct` / `lv_pct`.
5. **Quintile**: ordinal rank r = 1..N (ties by id), q = floor((r-1)*5/N)+1. Q5 is the top and makes the
   sleeve: `in_mom_sleeve` / `in_lv_sleeve`.
6. Trades happen at the open of T+1 = 2011-01-03.

When every number matches, set `hand_trace_verified: true` in `human_checks.yaml` (the human does this).
