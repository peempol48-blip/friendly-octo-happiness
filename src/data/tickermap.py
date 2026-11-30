"""Ticker-map suggestions for the human to review (the human alone edits data/ticker_map.csv).

A candidate is "X left the index and Y joined on the same day, and X has no price data". Prices alone cannot
tell a rename (Y carries X's history under a new ticker) from an ordinary swap of two companies, so nothing
is ever copied into ticker_map.csv. The candidates are only grouped by how much a mapping could gain:

- one_to_one: the only candidate on its date, and Y has history before the change (check this one by hand)
- many:       several candidates share the date, and Y has history before the change
- no_gain:    Y has no data, or its history starts at or after the change, so mapping X to Y adds no prices
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ORDER = {"one_to_one": 0, "many": 1, "no_gain": 2}


def suggest(cands: pd.DataFrame) -> pd.DataFrame:
    df = cands.copy()
    if df.empty:
        return df.assign(group=pd.Series(dtype="object"))

    def flag(col):
        return df[col].astype(str).str.strip().str.lower().isin(["true", "1"])

    gain = flag("new_has_data") & flag("new_history_before_date")
    alone = df.groupby("date")["old"].transform("size") == 1
    df["group"] = np.where(~gain, "no_gain", np.where(alone, "one_to_one", "many"))
    df["_k"] = df["group"].map(ORDER)
    return df.sort_values(["_k", "date", "old", "new"], kind="stable").drop(columns="_k").reset_index(drop=True)
