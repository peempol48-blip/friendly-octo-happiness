"""Verify the latest synthetic diagnostics and frozen development replay. No market requests."""

import json
from io import BytesIO

import pandas as pd
import yaml
from streamlit.testing.v1 import AppTest

from src.app_events import checked, load_events, load_replay
from src.manifest import sha256_file
from src.paths import get_paths
from tools.lab_check import app_environment


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    p = get_paths(False)
    ledger = sha256_file(p.ledger)
    review, days, grid, run = load_events(p.repo)
    r, series, lost = load_replay(p)
    raw = checked(p.reports / "event_replay", "leader_days.csv", r["files"])
    leader = pd.read_csv(BytesIO(raw), parse_dates=["date"])
    eligible = leader.status.isin(["rotation", "other"])
    rotation = leader.status.eq("rotation")
    require(
        leader.date.is_monotonic_increasing
        and leader.date.is_unique
        and leader.date.dt.year.between(2006, 2018).all()
        and (rotation == (leader.leader_return.le(-0.02) & leader.peer_breadth.gt(0.5))).all(),
        "Invalid development events",
    )
    monitor = review["monitor"]
    require(len(days) > 0 and days.session.diff().dropna().eq(1).all(), "Missing exchange sessions")
    require((days.on_time + days.late + days.missed).eq(days.reference_events).all(), "Unmatched news")
    require(len(pd.read_csv(BytesIO(grid))) == 144, "Unexpected stress grid")
    frame = pd.read_csv(BytesIO(series)).pivot(index="month", columns="book", values="return_net")
    require(
        len(frame) == r["months"] == 156
        and abs((frame.selection - frame.static).mean() - r["mean_delta"]) < 1e-12,
        "Continuous replay mismatch",
    )
    require(
        pd.read_csv(BytesIO(lost)).missing_reason.value_counts().to_dict() == r["reasons"], "Exit mismatch"
    )
    require(
        set(review["diagnostic"]["by_type"]) == {"original", "no_family", "gate_off"}, "Incomplete variants"
    )
    root = p.repo / "event_rotation"
    options = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf8"))
    missing = [name for name, path in options["inputs"].items() if path and not (root / path).is_file()]
    require(not (p.holdout_report / "summary.md").exists(), "Use a separate development workspace")
    with app_environment():
        app = AppTest.from_file(str(p.repo / "app.py"), default_timeout=120)
        app.session_state["view"] = "Events"
        app.run()
        require(not app.error and not app.exception and len(app.metric) >= 6, "Cannot load Events")
        require(any(m.value == str(len(days)) for m in app.metric), "Stale day count")
        app.selectbox[0].set_value("all").run()
        require(
            not app.error and not app.exception and any(len(t.value) == len(days) for t in app.dataframe),
            "Cannot display all sessions",
        )
        app.selectbox[0].set_value("rotation").run()
        require(not app.exception and not app.error, "Cannot display leader rotation")
    require(sha256_file(p.ledger) == ledger, "Ledger changed during check")
    status = {
        "software": "CHECKED",
        "event_run": run,
        "evidence": "SIMULATED_ONLY",
        "real_event_data": "BLOCKED_DATA" if missing else "NEEDS_SEPARATE_AUDIT",
        "missing_inputs": missing,
        "development_months": len(frame),
        "development_days_measured": int(eligible.sum()),
        "development_days_unmeasured": int((~eligible).sum()),
        "rotation_days": int(rotation.sum()),
        "rotation_negative_portfolio_days": int((rotation & leader.portfolio_net.lt(0)).sum()),
        "rotation_following_open_rebounds": int((rotation & leader.next_open_to_open.gt(0)).sum()),
        "validation_q2_down_days": int(
            (leader.date.dt.year.ge(2011) & leader.quarter.eq(2) & leader.trend.eq("down")).sum()
        ),
        "unpriced_exits": sum(r["reasons"].values()),
        "volume_flags": r["volume_flags"],
        "sessions": len(days),
        "silent_price_signals": monitor["price_silent"],
        "independent_reference": monitor["independent_reference"],
        "real_strategy_verified": False,
    }
    dest = p.reports / "event_replay" / "check.json"
    dest.write_text(json.dumps(status, indent=2), encoding="utf8")
    print(json.dumps(status))


if __name__ == "__main__":
    verify()
