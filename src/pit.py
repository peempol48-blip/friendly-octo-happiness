"""Point-in-time access (CLAUDE.md §3 rule 1, §9.3 rule 8).

Every value used to make a decision at T comes through `PITView(as_of=T)`. `realized()` gives the
execution simulator prices up to a period end (never past the dev data), and it refuses holdout
dates exactly like a view does.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FIELDS = ("open", "close", "adj_close", "adj_open", "volume", "dividends", "splits")


class LookAheadError(Exception):
    pass


class HoldoutSealedError(Exception):
    pass


class Panel:
    """Long panel (date, id, fields...) with lazily pivoted wide float64 frames."""

    def __init__(self, long: pd.DataFrame, holdout_start, allow_holdout: bool = False):
        self.holdout_start = pd.Timestamp(holdout_start)
        self.allow_holdout = allow_holdout
        long = long.copy()
        long["date"] = pd.to_datetime(long["date"])
        if not allow_holdout and (long["date"] >= self.holdout_start).any():
            # a dev panel must never carry holdout rows
            long = long[long["date"] < self.holdout_start]
        self._long = long.sort_values(["date", "id"]).reset_index(drop=True)
        self.dates = pd.DatetimeIndex(sorted(self._long["date"].unique()))
        self.ids = sorted(self._long["id"].unique())
        self._wide: dict[str, pd.DataFrame] = {}

    # ---- construction -------------------------------------------------------
    @classmethod
    def load(cls, processed, holdout_start) -> Panel:
        df = pd.read_parquet(Path(processed) / "panel_dev.parquet")
        return cls(df, holdout_start)

    @classmethod
    def from_long(cls, df: pd.DataFrame, holdout_start, allow_holdout: bool = False) -> Panel:
        p = cls.__new__(cls)
        p.holdout_start = pd.Timestamp(holdout_start)
        p.allow_holdout = True  # keep holdout rows in memory; access is still checked per call
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        p._long = df.sort_values(["date", "id"]).reset_index(drop=True)
        p.dates = pd.DatetimeIndex(sorted(p._long["date"].unique()))
        p.ids = sorted(p._long["id"].unique())
        p._wide = {}
        p._sealed_by_default = not allow_holdout
        return p

    # ---- internals ------------------------------------------------------------
    def wide(self, field: str) -> pd.DataFrame:
        if field not in self._wide:
            if field not in self._long.columns:
                raise KeyError(f"field {field!r} not in panel")
            w = self._long.pivot(index="date", columns="id", values=field)
            w = w.reindex(index=self.dates, columns=self.ids).astype("float64")
            self._wide[field] = w
        return self._wide[field]

    def _check(self, as_of: pd.Timestamp, allow_holdout: bool) -> None:
        if as_of >= self.holdout_start and not allow_holdout:
            raise HoldoutSealedError(f"{as_of.date()} is in the sealed holdout (from {self.holdout_start.date()})")

    # ---- public ---------------------------------------------------------------
    def view(self, as_of, allow_holdout: bool = False) -> PITView:
        as_of = pd.Timestamp(as_of)
        self._check(as_of, allow_holdout)
        return PITView(self, as_of, allow_holdout)

    def realized(self, field: str, end, start=None, allow_holdout: bool = False) -> pd.DataFrame:
        """Realized prices for simulation/evaluation up to `end` (inclusive)."""
        end = pd.Timestamp(end)
        self._check(end, allow_holdout)
        w = self.wide(field)
        return w.loc[pd.Timestamp(start) if start is not None else None: end]


class PITView:
    def __init__(self, panel: Panel, as_of: pd.Timestamp, allow_holdout: bool):
        self.panel = panel
        self.as_of = as_of
        self.allow_holdout = allow_holdout

    def get(self, field: str, as_of=None, start=None, ids=None) -> pd.DataFrame:
        a = self.as_of if as_of is None else pd.Timestamp(as_of)
        if a > self.as_of:
            raise LookAheadError(f"requested {a.date()} but this view is as of {self.as_of.date()}")
        self.panel._check(a, self.allow_holdout)
        w = self.panel.wide(field).loc[pd.Timestamp(start) if start is not None else None: a]
        if ids is not None:
            w = w.reindex(columns=list(ids))
        return w

    def tail(self, field: str, n: int, ids=None) -> pd.DataFrame:
        """Last n trading-day rows ending at as_of (positional window, T included)."""
        w = self.panel.wide(field)
        pos = int(w.index.searchsorted(self.as_of, side="right"))
        out = w.iloc[max(0, pos - n):pos]
        if ids is not None:
            out = out.reindex(columns=list(ids))
        return out
