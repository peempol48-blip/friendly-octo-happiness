import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from rotation.cli import app, verify_manifest
from rotation.clock import Clock, end_of_date
from rotation.config import Config, load_config
from rotation.data import asof, audit, ingest, normalize
from rotation.knowledge import cases
from rotation.market import Market, graph_asof, total_return
from rotation.models import assess, calibration
from rotation.portfolio import select, simulate
from rotation.replay import clusters, snapshot
from rotation.study import blocks, effect, fit_market


@pytest.fixture(scope="module")
def env():
    c = load_config("configs/fixture.yaml", "fixture")
    clock = Clock(c)
    d, report = ingest(c, clock)
    assert not report["blockers"]
    return c, clock, d, Market(d, clock)


@pytest.fixture(scope="module")
def run():
    root = Path("artifacts/fixture")
    if not (root / "LATEST").exists():
        r = CliRunner().invoke(app, ["run", "--config", "configs/fixture.yaml", "--mode", "fixture"])
        assert r.exit_code == 0, r.output
    return root / (root / "LATEST").read_text().strip()


@pytest.fixture(scope="module")
def result(run):
    return {p.stem: pd.read_parquet(p) for p in run.glob("*.parquet")}


@pytest.fixture(scope="module")
def validation(run):
    return json.loads((run / "validation.json").read_text())


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("event", "horizons_sessions", [0]),
        ("policy", "one_way_cost_bps", -1),
        ("policy", "max_position_weight", 2),
        ("splits", "train", ["2021-01-01", "2020-01-01"]),
        ("policy", "allow_live_orders", True),
        ("paths", "raw_dir", "../data"),
    ],
)
def test01_bad_config(env, section, key, value):
    data = env[0].model_dump()
    data[section][key] = value
    with pytest.raises(ValueError):
        Config.model_validate(data)


def test01_mode():
    with pytest.raises(ValueError):
        load_config("configs/fixture.yaml", "research")


def test02_no_fallback(tmp_path, monkeypatch):
    cfg = Path("configs/research.yaml").absolute()
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(app, ["run", "--config", str(cfg), "--mode", "research"])
    assert r.exit_code == 3 and "BLOCKED_DATA" in r.output
    assert not Path("artifacts/fixture").exists()
    assert not Path("artifacts/research/holdout.json").exists()


def test03_versions(env):
    news = env[2]["news_versions"]
    assert not news.duplicated(["news_id", "version_id"]).any()
    assert len(normalize("news_versions", pd.concat([news, news.head(1)]))) == len(news)
    assert env[2]["events"].event_cluster_id.duplicated().any()


@pytest.mark.parametrize(
    "time,expected",
    [
        ("2022-01-17T13:00Z", "2022-01-19T14:30Z"),
        ("2022-03-11T22:00Z", "2022-03-15T13:30Z"),
        ("2022-03-12T12:00Z", "2022-03-15T13:30Z"),
        ("2022-11-25T18:16Z", "2022-11-29T14:30Z"),
        ("2022-11-25T18:14Z", "2022-11-28T14:30Z"),
    ],
)
def test04_sessions(env, time, expected):
    clock = env[1]
    t = pd.Timestamp(time)
    _, q = clock.align(t, t)
    assert clock.opens[clock.entry(clock.checks[q])] == pd.Timestamp(expected)


def test05_date_only(env):
    assert end_of_date("2022-06-06", "America/New_York") == pd.Timestamp(
        "2022-06-07T03:59:59.999999999Z"
    )
    with pytest.raises(ValueError):
        end_of_date("2022-01-01", None)
    with pytest.raises(ValueError):
        normalize("events", env[2]["events"].assign(event_time="2020-01-01"))


def test06_temporal(env):
    _, clock, d, _ = env
    t = clock.checks[300]
    for k, start, end in [
        ("securities", "ticker_valid_from", "ticker_valid_to"),
        ("membership", "effective_from", "effective_to"),
        ("sectors", "valid_from", "valid_to"),
    ]:
        x = d[k].iloc[:1].copy()
        x[end] = t
        assert asof(x, t, start, end).empty
        x[end] = clock.checks[350]
        x["available_at"] = clock.checks[310]
        assert asof(x, t, start, end).empty
    assert asof(
        pd.DataFrame({"available_at": [t, clock.checks[301]], "value": [1, 2]}), t
    ).value.tolist() == [1]


def test07_future_change(env):
    c, clock, d, m = env
    u, events = clusters(m, c)
    ev = events[0]
    group = u[u.event_cluster_id == ev.event_cluster_id]
    old = pd.DataFrame(snapshot(m, group, ev, ev.q, 0))
    bars = d["bars"].copy()
    bars.loc[bars.available_at > clock.checks[ev.q], "close"] *= 5
    new = Market({**d, "bars": bars}, clock)
    pd.testing.assert_frame_equal(old, pd.DataFrame(snapshot(new, group, ev, ev.q, 0)))


def test08_future_outcome(env, result):
    c, clock, _, _ = env
    x = result["features"].query("offset==0 and family=='competition'").iloc[:144].copy()
    x["headline"] = "historical example"
    y = result["outcomes"]
    a = cases(x, y, c, clock, 1)
    fake = y.copy()
    fake.loc[fake.exit >= x.checkpoint.max(), "excess"] = 100
    pd.testing.assert_frame_equal(a, cases(x, fake, c, clock, 1))
    for k, r in zip(x.cluster, a.cases):
        assert k not in r.split("|")


def test09_ar_car():
    r = np.repeat(np.linspace(-0.02, 0.02, 150)[:, None], 2, axis=1)
    a, b = fit_market(r, 0, 130, 60)
    assert np.allclose([a, b], [0, 1])
    car, raw = effect(np.array([[0.01, 0.03], [0, -0.01]]), a, b)
    assert np.allclose([car, raw], [0.01, 0.0197])


def test10_missing(env, result):
    assert np.isnan(effect(np.array([[np.nan, 1]]), 0, 1)[0])
    assert result["event_impacts"].car.isna().any()
    assert np.isnan(env[3].rv[0, 1])


def test11_flow(result):
    e = result["rotation_evidence"]
    assert (
        e.type.eq("inferred_rotation").all()
        and e.observed_fund_flow.isna().all()
        and e.order_flow_pressure.isna().all()
    )


def test12_graph(env, result):
    _, clock, d, _ = env
    assert not graph_asof(d["edges"], clock.checks[20]).has_edge("SIM00", "SIM02")
    assert graph_asof(d["edges"], clock.checks[-1]).has_edge("SIM00", "SIM02")
    x = result["features"]
    assert x.substitution.gt(0).any() and x.contagion.lt(0).any() and "null" in set(x.family)


def test13_memory(result):
    d = result["knowledge"]
    assert d.cases.str.split("|").map(len).max() <= 10 and d.evidence_count.max() > 30
    assert d.contrary_peer_ids.str.len().max() > 0
    assert not d.cases.str.contains("E220").any()


def test14_alignment(env, result):
    d = result["outcomes"]
    assert (d.entry_at > d.decision_at + env[1].latency).all()
    assert (d.exit - d.entry == d.horizon).all()
    assert np.allclose(d.net, d.total_return - d.benchmark_return - 0.002, equal_nan=True)
    assert (d.label_available_at.dropna() >= d.loc[d.label_available_at.notna(), "exit_at"]).all()


def test15_corporate_actions(env):
    p = np.array([[100.0], [51.0]])
    assert total_return(p, np.array([[1], [2]]), np.array([[0], [1]]), 0, 0, 1) == pytest.approx(0.04)
    assert np.isnan(total_return(p, np.ones_like(p), np.zeros_like(p), 0, 0, 2))
    c, clock, d, _ = env
    report = {"blockers": [], "warnings": []}
    audit({**d, "corporate_actions": d["corporate_actions"].assign(type="delisting")}, c, clock, report)
    assert any("terminal" in s for s in report["blockers"])


def test16_splits(validation):
    for v in validation["forecasts"].values():
        assert len(v["development"]) >= 8
        assert all(i["last_exit"] + 5 < i["first_test"] for i in v["development"])


def test17_omitted(validation):
    for v in validation["forecasts"].values():
        stress = v["unseen_family_stress"]
        assert stress["competition"]["train_clusters"] < stress["unseen"]["train_clusters"]
        assert stress["competition"]["calibration_clusters"] < stress["unseen"]["calibration_clusters"]
        assert all(r["policy"] == "Abstain" for r in stress.values())


def test18_insufficient():
    x = np.ones((40, 2))
    for y, g in [(np.zeros(40), np.arange(40)), (np.arange(40) % 2, np.arange(40) % 10)]:
        assert np.isnan(calibration(x, y, x, y, x, g, 1, 30)).all()


def test19_unknown(result):
    p = result["decisions"]
    unknown = p[p.family == "unseen"]
    assert len(unknown) > 0 and unknown.p_net_excess.isna().all() and unknown.status.eq("Abstain").all()
    assert p.p_net_excess.dropna().between(0, 1).all()


def test20_channels(result):
    d = result["hypotheses"]
    assert ((d.substitution > 0) & (d.contagion < 0)).any()


def test21_updated(result):
    x = result["features"]
    assert x.key.is_unique and x.groupby("cluster").event_id.nunique().max() > 1
    assert (x.max_input_available_at <= x.decision_at).all()


def test22_policy(env, result):
    c = env[0]
    assert assess(0.6, 0.01, 0.001, True, c)[0] == "Candidate"
    assert assess(0.59, 0.01, 0.001, True, c)[0] == "Wait"
    assert assess(0.7, 0.01, 0, True, c)[0] == "Wait"
    assert assess(0.7, 0.01, 0.001, False, c)[0] == "Abstain"
    d = result["decisions"]
    assert (
        set(d.status) == {"Wait", "Candidate", "Abstain"}
        and d[d.status != "Candidate"]["rank"].isna().all()
    )


def test23_book(env, result):
    p = result["portfolio"]
    assert p.cash.min() >= 0 and np.allclose(p.cash + p.holdings, p.nav)
    d = result["decisions"].head(24).copy()
    d["sector"] = "one"
    w = select(pd.concat([d, d]), "M1", env[0].policy, np.random.default_rng(1))
    assert max(w.values()) <= 0.2 and sum(w.values()) <= 0.4
    assert not result["trades"].duplicated(["model", "bps", "session", "security_id", "side"]).any()


def test24_ledger(result):
    trades = result["trades"]
    assert np.allclose(trades.fee, trades.quantity * trades.price * trades.bps / 1e4)
    for (model, bps), g in trades.groupby(["model", "bps"]):
        p = result["portfolio"]
        assert np.isclose(g.fee.sum(), p[(p.model == model) & (p.bps == bps)].fees.sum())


def test24_missing_exit(env):
    c, clock, _, m = env
    start = clock.bounds(c.splits.holdout)[0]
    old = m.open[start + 1, 0]
    try:
        m.open[start + 1, 0] = np.nan
        with pytest.raises(ValueError, match="Unsettled"):
            simulate(m, c, {start: {"SIM00": 0.2}}, "M6", 10)
    finally:
        m.open[start + 1, 0] = old


def test25_baselines(result, validation):
    p = result["portfolio"].query("bps==10")
    assert p.groupby("model").session.nunique().nunique() == 1
    assert {"M0", "M1", "M2", "M3", "M4", "M5", "M6", "MatchedSPY"} <= set(p.model)
    assert validation["primary"]["primary"] == "M6_vs_M2"


def test26_overlap(validation):
    assert list(blocks([(12, 13), (2, 4), (3, 6), (6, 8)])) == [1, 0, 0, 0]
    g = validation["primary"]
    assert 30 <= g["blocks"] < g["sessions"] and g["lower"] <= g["upper"]


def test27_reproducible(run, env):
    first = verify_manifest(run, env[0])
    runs = sorted(run.parent.glob("*/manifest.json"))
    previous = [json.loads(p.read_text()) for p in runs if p.parent != run]
    same = [
        p
        for p in previous
        if p["code_hash"] == first["code_hash"] and p["config_hash"] == first["config_hash"]
    ]
    if not same:
        r = CliRunner().invoke(app, ["run", "--config", "configs/fixture.yaml", "--mode", "fixture"])
        assert r.exit_code == 0, r.output
        latest = (run.parent / "LATEST").read_text()
        same = [verify_manifest(run.parent / latest, env[0])]
    assert first["artifacts"] == same[-1]["artifacts"]


def test28_dashboard(run, monkeypatch):
    import os

    if os.name == "nt" and os.getenv("ROTATION_OFFLINE_TEST") == "1":
        import asyncio

        # No server or socket in this synchronous AppTest environment.
        class OfflineLoop(asyncio.SelectorEventLoop):
            def _make_self_pipe(self):
                pass

            def _close_self_pipe(self):
                pass

            def _write_to_self(self):
                pass

        monkeypatch.setattr(asyncio, "new_event_loop", OfflineLoop)
    from streamlit.testing.v1 import AppTest

    ui = AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=60).run()
    assert not ui.exception and len(ui.metric) == 8 and len(ui.tabs) == 4
    assert "SIMULATED" in ui.warning[0].value
    ui.sidebar.selectbox[0].select(3).run()
    assert not ui.exception


def test29_stale(tmp_path, env, run):
    copy = tmp_path / "copy"
    shutil.copytree(run, copy)
    (copy / "report.md").write_text("modified")
    with pytest.raises(ValueError, match="Stale"):
        verify_manifest(copy, env[0])
    with pytest.raises(FileNotFoundError):
        verify_manifest(tmp_path, env[0])


def test30_report(run, validation):
    assert "Simulated" in (run / "report.md").read_text(encoding="utf8")
    assert validation["primary"]["alpha"] == "ALPHA_NOT_ESTABLISHED"
    assert len(validation["books"]) >= 20
