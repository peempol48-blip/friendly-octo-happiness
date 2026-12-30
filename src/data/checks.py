"""Data checks that compare fields with each other (QUESTIONS.md R29).

`quality_flags` in build_panel.py looks at one field at a time. These checks look for four defects that pass it:

1. open_scale          Open on another split scale than Close (trades and forward returns are open to open)
2. identity            a price series that belongs to another company, from the notes in data/identity_notes.csv
3. reused_ticker       Yahoo history of a new company used inside the old company's membership spell
4. split_and_dividend  a spin-off entered both as a split and as a dividend, so it is adjusted twice

Nothing here changes data. `propose_fixes` returns rows shaped like data/overrides.csv; only the human copies
them (CLAUDE.md §9.3 rule 5). Development dates only: callers pass the dev panel and the dev universe.
The constants are data-hygiene thresholds, not research rules.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

OPEN_SCALE_BAND = 1.6             # open this far (as a ratio) from BOTH the day's close and the previous close
OPEN_SCALE_MIN_DAYS = 10          # fewer days are flagged, but no exclusion is proposed
EVENT_MIN_YIELD = 0.03            # a dividend above 3% of the price on a split day is not an ordinary dividend
EVENT_MIN_GAP = 1e-6              # adjusted return minus price return below this: already corrected
DOUBLE_COUNT_RANGE = (0.9, 2.0)   # dividend yield / value removed by the split ratio
LOW_DOLLAR_VOLUME = 5.0e6         # same threshold as build_panel.SUSPECT_MEDIAN_DOLLAR_VOLUME
IMPLAUSIBLE_DOLLAR_VOLUME = 1.0e6 # below this no index member is plausible: propose; in between: review

PROPOSAL_COLS = ["status", "check", "id", "date", "field", "value", "reason"]
EVENT_COLS = ["id", "date", "ratio", "dividend_yield", "price_return", "adj_return", "double_counted"]
SPELL_COLS = ["id", "member_from", "priced_from", "last_member_date", "priced_months"]
IDENTITY_COLS = ["id", "action", "until", "target", "evidence"]
IDENTITY_ACTIONS = ("exclude_until", "review_until", "map_to", "keep")


# ----------------------------------------------------------------------------- 1. open scale
def open_scale_days(open_: pd.Series, close: pd.Series) -> pd.Series:
    """Days whose open is more than OPEN_SCALE_BAND away, in the same direction, from the close of that day and
    from the previous close. A real gap agrees with one of the two."""
    band = np.log(OPEN_SCALE_BAND)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.log(open_ / close)
        b = np.log(open_ / close.ffill().shift(1))
    return ((a > band) & (b > band)) | ((a < -band) & (b < -band))


# ----------------------------------------------------------------------------- 4. split and dividend together
def _is_share_ratio(x: float) -> bool:
    """True for ratios of whole shares (2, 1.5, 0.25, 4/3); spin-off value ratios look like 1.319."""
    r = x if x >= 1 else 1 / x
    return abs(r - float(Fraction(r).limit_denominator(4))) < 2e-4


def _in_member_months(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    u = universe.loc[universe["priced"].astype(bool), ["id", "date"]]
    keys = pd.DataFrame({"id": u["id"], "_m": u["date"].dt.to_period("M")}).drop_duplicates()
    return panel.assign(_m=panel["date"].dt.to_period("M")).merge(keys, on=["id", "_m"]).drop(columns="_m")


def split_dividend_events(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Priced-member days with a split and a large dividend, whose adjusted return differs from the price return.

    `close` is already split-adjusted. When the split ratio is a value ratio (not a share ratio) and the dividend
    removes about the same share of the value, one spin-off was adjusted twice and the price return is the right
    one (`double_counted`). Other rows need a human."""
    p = panel.sort_values(["id", "date"])
    g = p.groupby("id")
    prev = g["close"].shift(1)
    p = p.assign(price_return=p["close"] / prev - 1, adj_return=p["adj_close"] / g["adj_close"].shift(1) - 1,
                 dividend_yield=p["dividends"] / prev, ratio=p["splits"])
    p = p[~p["ratio"].isin([0.0, 1.0]) & p["ratio"].notna() & (p["dividend_yield"] > EVENT_MIN_YIELD)
          & ((p["adj_return"] - p["price_return"]).abs() > EVENT_MIN_GAP)]
    p = _in_member_months(p, universe)
    removed = 1 - 1 / p["ratio"]
    rel = p["dividend_yield"] / removed
    p["double_counted"] = ((p["ratio"] > 1) & ~p["ratio"].map(_is_share_ratio).astype(bool)
                           & rel.between(*DOUBLE_COUNT_RANGE))
    return p[EVENT_COLS].sort_values(["date", "id"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- 3. reused tickers
def reused_spells(universe: pd.DataFrame) -> pd.DataFrame:
    """Membership spells that start as `ticker_reuse` (Yahoo history began too late, so it is another company's)
    and are priced later in the same spell. A new spell after a gap in membership is a new member."""
    pos = {d: k for k, d in enumerate(sorted(universe["date"].unique()))}
    rows = []
    for i, g in universe[universe["id"].isin(universe.loc[universe["missing_reason"] == "ticker_reuse", "id"])
                         ].sort_values("date").groupby("id"):
        spell = (g["date"].map(pos).diff() != 1).cumsum()
        for _, s in g.groupby(spell):
            priced = s[s["priced"].astype(bool)]
            if (s["missing_reason"] == "ticker_reuse").any() and len(priced):
                rows.append((i, s["date"].min(), priced["date"].min(), s["date"].max(), int(len(priced))))
    return pd.DataFrame(rows, columns=SPELL_COLS)


# ----------------------------------------------------------------------------- 2. identity notes
def load_identity(path: Path) -> pd.DataFrame:
    """data/identity_notes.csv: which company a series belongs to, where prices alone cannot tell.
    exclude_until = the series is another company up to `until`; review_until = only part of the time before `until`
    is wrong, so the human weighs the good months lost against the bad ones kept; map_to = the member's history is under `target`;
    keep = checked, no exclusion."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=IDENTITY_COLS)
    n = pd.read_csv(path, dtype=str).fillna("")
    if not set(IDENTITY_COLS) <= set(n.columns):
        raise ValueError(f"{path} needs columns {IDENTITY_COLS}")
    n = n[IDENTITY_COLS].apply(lambda c: c.str.strip())
    n["until"] = pd.to_datetime(n["until"].where(n["until"] != ""), errors="coerce")
    for r in n.itertuples():
        if r.action not in IDENTITY_ACTIONS or not r.evidence or (r.action.endswith("_until") and pd.isna(r.until)) \
                or (r.action == "map_to" and not r.target):
            raise ValueError(f"{path}: unusable row for {r.id} ({r.action})")
    if n["id"].duplicated().any():
        raise ValueError(f"{path}: one row per id")
    return n


# ----------------------------------------------------------------------------- the human accepts proposals
def accept_proposals(proposals: Path, overrides: Path, ticker_map: Path) -> tuple[int, int]:
    """Append the `propose` rows to overrides.csv and ticker_map.csv; returns how many rows each file gained.
    Confirmed rows are never rewritten. A proposal that contradicts one stops everything before any write."""
    def read(path):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except pd.errors.EmptyDataError as e:
            raise ValueError(f"{Path(path).name} is empty; restore it or run `datacheck` again. Nothing was "
                             "written") from e

    p = read(proposals)
    p = p[p["status"] == "propose"]
    is_map = p["field"] == "ticker_map"
    todo = []
    for path, cols, keys, new in (
            (Path(overrides), ["id", "date", "field", "value", "reason"], ["id", "date", "field"], p[~is_map]),
            (Path(ticker_map), ["old", "new", "date", "note"], ["old"],
             p[is_map].rename(columns={"id": "old", "value": "new", "reason": "note"}))):
        have = read(path) if path.exists() else pd.DataFrame(columns=cols)
        val = "value" if "value" in cols else "new"
        seen = {tuple(r[k] for k in keys): r[val] for r in have.to_dict("records")}
        add = []
        for r in new.to_dict("records"):
            key = tuple(r[k] for k in keys)
            if key not in seen:
                seen[key] = r[val]
                add.append(r)
            elif seen[key] != r[val]:
                raise ValueError(f"{r[keys[0]]} has two answers for {path.name}: {seen[key]!r} (confirmed, or earlier "
                                 f"in the proposals) and {r[val]!r}; decide by hand")
        todo.append((path, have, pd.DataFrame(add, columns=cols)))
    for path, have, add in todo:
        if len(add):
            with path.open("w", encoding="utf-8", newline="") as fh:
                pd.concat([have, add], ignore_index=True).fillna("").to_csv(fh, index=False, lineterminator="\n")
    return len(todo[0][2]), len(todo[1][2])


# ----------------------------------------------------------------------------- flags and proposals
def _open_scale_by_id(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["id", "date"])
    bad = pd.concat([open_scale_days(g["open"], g["close"]) for _, g in p.groupby("id")]) if len(p) else []
    b = _in_member_months(p[bad], universe) if len(p) else p
    b = b.assign(r=b["open"] / b["close"])
    return b.groupby("id").agg(days=("r", "size"), ratio=("r", "median"), first=("date", "min"), last=("date", "max"))


def check_flags(panel: pd.DataFrame, universe: pd.DataFrame) -> list[dict]:
    """Rows for data/data_quality.csv (id, date, end_date, flag, value)."""
    out = [{"id": r.Index, "date": r.first, "end_date": r.last, "flag": "open_scale_mismatch", "value": float(r.days)}
           for r in _open_scale_by_id(panel, universe).itertuples()]
    out += [{"id": r.id, "date": r.date, "end_date": r.date, "flag": "split_and_dividend_same_day",
             "value": float(r.adj_return)} for r in split_dividend_events(panel, universe).itertuples()]
    out += [{"id": r.id, "date": r.priced_from, "end_date": r.last_member_date, "flag": "reused_ticker_priced",
             "value": float(r.priced_months)} for r in reused_spells(universe).itertuples()]
    return out


def _dollar_volume(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    m = _in_member_months(panel, universe)
    m = m.assign(dv=m["close"] * m["volume"], zero=m["volume"] == 0)
    return m.groupby("id").agg(dv=("dv", "median"), zero=("zero", "mean"))


def propose_fixes(panel: pd.DataFrame, universe: pd.DataFrame, identity: pd.DataFrame, last_date,
                  decided: set | frozenset = frozenset()) -> pd.DataFrame:
    """One proposal per defect. status `propose` = the evidence is in the data or in a note with a source;
    `review` = the human has to decide, and an empty value must be filled in (build refuses it otherwise).
    `decided` = (id, date) of the event_return rows the human already confirmed; they are not listed again."""
    rows, whole, until = [], set(), {}

    def add(status, check, i, date, field, value, reason):
        rows.append(dict(zip(PROPOSAL_COLS, (status, check, i, date, field, value, reason), strict=True)))

    have = set(panel["id"])
    settled = set(identity["id"])
    # a renamed member usually has no prices of its own: then the member list must hold it and the panel the target
    renamed = (identity["action"] == "map_to") & identity["id"].isin(set(universe["id"])) & identity["target"].isin(have)
    for r in identity[identity["id"].isin(have) | renamed].itertuples():
        if r.action == "exclude_until":
            until[r.id] = r.until
            add("propose", "identity", r.id, str(r.until.date()), "exclude_until", "true", r.evidence)
        elif r.action == "review_until":
            add("review", "identity", r.id, str(r.until.date()), "exclude_until", "true", r.evidence)
        elif r.action == "map_to":
            whole.add(r.id)
            add("propose", "identity", r.id, "all", "ticker_map", r.target, r.evidence)

    spells = reused_spells(universe)
    dv, sc = _dollar_volume(panel, universe), _open_scale_by_id(panel, universe)
    sc = sc[sc["days"] >= OPEN_SCALE_MIN_DAYS]
    thin = dv[dv["dv"] < LOW_DOLLAR_VOLUME]
    for i in sorted((set(sc.index) | set(thin.index)) - settled):
        why = []
        if i in sc.index:
            s = sc.loc[i]
            why.append(f"open is {s['ratio']:.2f} times the close on {int(s['days'])} days")
        if i in thin.index:
            why.append(f"median daily dollar volume {thin.at[i, 'dv']:,.0f} while a member, "
                       f"no volume on {thin.at[i, 'zero']:.0%} of days")
        sure = i in sc.index or thin.at[i, "dv"] < IMPLAUSIBLE_DOLLAR_VOLUME
        if not sure and i in set(spells["id"]):
            continue                                        # the reuse rule below already covers it
        if sure:
            whole.add(i)
        add("propose" if sure else "review", "open_scale" if i in sc.index else "low_dollar_volume", i, "all",
            "exclude", "true", "; ".join(why) + ("" if sure else ": low, but it may be the real company"))

    for r in spells[~spells["id"].isin(settled | whole)].itertuples():
        until[r.id] = max(r.last_member_date, until.get(r.id, r.last_member_date))
        tail = ("; the spell reaches the last development month, so check when the series becomes the member's own"
                if r.last_member_date == universe["date"].max() else "")
        add("propose", "reused_ticker", r.id, str(r.last_member_date.date()), "exclude_until", "true",
            f"member since {r.member_from.date()} but Yahoo history starts about {r.priced_from.date()}: another "
            f"company's prices on {r.priced_months} member months{tail}")

    for e in split_dividend_events(panel, universe).itertuples():
        if (e.id, e.date) in decided or e.id in whole or e.date <= until.get(e.id, pd.Timestamp.min):
            continue
        what = (f"split {e.ratio:g} and a dividend of {e.dividend_yield:.1%} on one day: price return "
                f"{e.price_return:+.2%}, adjusted return {e.adj_return:+.2%}")
        if e.double_counted:
            add("propose", "split_and_dividend", e.id, str(e.date.date()), "event_return", f"{e.price_return:.8f}",
                what + "; one spin-off adjusted twice, use the price return")
        else:
            add("review", "split_and_dividend", e.id, str(e.date.date()), "event_return", "",
                what + "; fill in the day's true total return, or leave the row out")
    out = pd.DataFrame(rows, columns=PROPOSAL_COLS)
    found = out.loc[(out["check"] != "identity") & (out["date"] != "all"), "date"]      # notes use public dates
    if (pd.to_datetime(found) > pd.Timestamp(last_date)).any():
        raise ValueError("a proposal is dated after the development period")
    return out.sort_values(["status", "check", "id", "date"], kind="stable").reset_index(drop=True)
