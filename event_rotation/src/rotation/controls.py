"""Evaluate timestamped daily alerts against a separately supplied session calendar.
One binary alert per session, optional one-session late match. Reference never enters training.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare_calendar(days, reference):
    expected = pd.to_datetime(days.date, utc=True).dt.normalize()
    ref = reference.copy()
    ref["date"] = pd.to_datetime(ref.date, utc=True).dt.normalize()
    if (
        expected.duplicated().any()
        or not expected.is_monotonic_increasing
        or ref.date.duplicated().any()
        or set(expected) != set(ref.date)
        or not ref.event.isin([0, 1]).all()
        or not ref.feed_ok.isin([0, 1]).all()
    ):
        raise ValueError("Need exactly one labelled row per trading day, event and feed_ok in {0,1}")
    ref = ref.set_index("date").loc[expected].reset_index()
    usable = ref.feed_ok.eq(1).to_numpy() & days.price_valid.to_numpy(dtype=bool)
    events = ref.event.eq(1).to_numpy()
    alarms = days.price_signal.to_numpy(dtype=bool) & usable
    results = np.where(usable, np.where(events, "missed", "quiet"), "unavailable").astype(object)
    results[events & alarms] = "on_time"
    free = alarms & ~events
    for i in np.flatnonzero(results == "missed"):
        if i + 1 < len(free) and free[i + 1]:
            results[i] = "late"
            results[i + 1] = "matched_late"
            free[i + 1] = False
    results[free] = "false_alarm"
    ref["result"] = results
    ref["price_signal"] = days.price_signal.to_numpy()
    n = int((usable & events).sum())
    normal = int((usable & ~events).sum())
    counts = {
        k: int((results == k).sum()) for k in ("on_time", "late", "missed", "unavailable", "false_alarm")
    }
    return ref, {
        **counts,
        "reference_events": int(events.sum()),
        "unscorable_events": int((events & ~usable).sum()),
        "on_time_rate": counts["on_time"] / n if n else None,
        "false_per_100": 100 * counts["false_alarm"] / normal if normal else None,
        "normal_days": normal,
    }


def stress_grid(bps):
    """Two-asset illustrative stress, starting at 10% leader, other 90% constant.
    Includes full loss through the next executable open. Both branches marked at the next close.
    """
    rows = []
    for shock in (-0.05, -0.15, -0.30):
        for opening in (0.0, -0.05):
            for bounce in (-0.10, 0.0, 0.10):
                for filled in (True, False):
                    for fee in sorted(set(bps)):
                        before = 0.1 * (1 + shock) * (1 + opening)
                        rest = 0.9 * 1.01
                        frozen = rest + before * (1 + bounce)
                        adjusted = rest + before * (1 - fee / 10000) if filled else frozen
                        rows.append(
                            {
                                "shock": shock,
                                "gap": opening,
                                "next_move": bounce,
                                "filled": filled,
                                "cost_bps": fee,
                                "before_trade": rest + before - 1,
                                "hold": frozen - 1,
                                "exit_to_cash": adjusted - 1,
                                "difference": adjusted - frozen,
                            }
                        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("days", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    scored, summary = compare_calendar(pd.read_parquet(args.days), pd.read_csv(args.reference))
    scored.to_csv(args.out, index=False, mode="x")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
