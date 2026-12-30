import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rotation.clock import Clock
from rotation.config import load_config
from rotation.data import ingest
from rotation.market import Market
from rotation.models import fold
from rotation.replay import build_features, build_labels, clusters


def test_fixed_cutoff_after_close():
    clock = Clock(load_config("configs/fixture.yaml", "fixture"))
    t = pd.Timestamp("2023-06-05T21:00Z")
    _, q = clock.align(t, t)
    assert clock.checks[q] == pd.Timestamp("2023-06-06T20:15Z")
    assert clock.opens[clock.entry(clock.checks[q])] == pd.Timestamp("2023-06-07T13:30Z")
    assert clock.opens[clock.responsive(t, True)] == pd.Timestamp("2023-06-06T13:30Z")
    assert clock.responsive(t, False) is None


def test_whole_cluster_purge():
    c = load_config("configs/fixture.yaml", "fixture")
    clock = Clock(c)
    end = clock.bounds(c.splits.train)[1]
    x = pd.DataFrame(
        {
            "cluster": ["x", "x", "y"],
            "checkpoint": [end - 12, end - 8, end - 12],
            "exit": [end - 9, end - 5, end - 9],
            "available_session": [end - 9, end - 5, end - 9],
            "valid_input": True,
        }
    )
    assert fold(x, clock, c, c.splits.train).cluster.tolist() == ["y"]


def test_clock_and_labels_are_separate():
    c = load_config("configs/fixture.yaml", "fixture")
    clock = Clock(c)
    d, report = ingest(c, clock)
    assert report["full_universe"] is False
    market = Market(d, clock)
    updates, ev = clusters(market, c)
    x = build_features(market, c, updates, ev[:2])
    y = build_labels(x, market, c, ev[:2])
    assert not {"excess", "net", "total_return", "label_available_at"}.intersection(x)
    assert (x.max_input_available_at < x.decision_at).all()
    assert np.allclose((1 + y.missed_reaction) * (1 + y.remaining), 1 + y.total_impact)
    assert np.allclose(y.responsive_to_same_exit - y.remaining, y.opportunity_decay)
    i = y.iloc[0]
    market.open[i.entry, market.loc[i.security_id]] = np.nan
    assert np.isnan(market.forward(market.loc[i.security_id], i.entry, i.exit))


def test_unauthorized_files_refused(tmp_path, monkeypatch):
    c = load_config("configs/research.yaml", "research")
    monkeypatch.chdir(tmp_path)
    Path("data/raw").mkdir(parents=True)
    for p in c.inputs.values():
        if p:
            p.write_text("{}")
    tables, report = ingest(c, Clock(c))
    assert not tables and any("rights" in s for s in report["blockers"])


def test_matched_cash():
    root = Path("artifacts/fixture")
    path = root / (root / "LATEST").read_text().strip()
    t = pd.read_parquet(path / "trades.parquet")
    t = t[(t.side == "buy") & (t.bps == 10)]
    dates = t.groupby("model").session.agg(set)
    assert dates["M6"] == dates["MatchedM2"] == dates["MatchedSPY"]
    assert dates["M6Rank"] == dates["M2"]
    assert len(dates["M6"]) < len(dates["M2"])
    val = json.loads((path / "validation.json").read_text())
    assert val["primary"]["alpha"] == "ALPHA_NOT_ESTABLISHED"


def test_invalid_same_day_execution():
    c = load_config("configs/fixture.yaml", "fixture")
    clock = Clock(c)
    assert clock.entry(clock.opens[350] - clock.latency) == 351
    with pytest.raises(ValueError):
        clock.align(clock.opens[350], clock.opens[349])
