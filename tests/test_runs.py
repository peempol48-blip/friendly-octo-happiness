import json

import pytest

from src.paths import REPO, Paths
from src.runs import RunLookupError, data_fingerprint, is_stale, latest_pair, reusable_pair


def _run(root, rid, period, chash, exp="baseline", g0=True):
    d = root / "runs" / rid
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"run_id": rid, "period": period, "experiment": {"type": exp},
                                                "g0": {"pass": g0}, "config_hash": chash, "parent_run_id": None}),
                                    encoding="utf-8")


def test_latest_pair_uses_newest_complete_pair(tmp_path):
    _run(tmp_path, "001_train", "train", "aaa")
    _run(tmp_path, "002_validation", "validation", "aaa")
    _run(tmp_path, "003_validation", "validation", "bbb")  # newer, but no train run with config bbb
    tr, va = latest_pair(Paths(repo=REPO, root=tmp_path, fixture=True))
    assert (tr["run_id"], va["run_id"]) == ("001_train", "002_validation")


def test_latest_pair_prefers_newest_when_complete(tmp_path):
    _run(tmp_path, "001_train", "train", "aaa")
    _run(tmp_path, "002_validation", "validation", "aaa")
    _run(tmp_path, "003_train", "train", "bbb")
    _run(tmp_path, "004_validation", "validation", "bbb")
    tr, va = latest_pair(Paths(repo=REPO, root=tmp_path, fixture=True))
    assert (tr["run_id"], va["run_id"]) == ("003_train", "004_validation")


# ---------------------------------------------------------------- runs are tied to the data they were made on
def _with_data(root, rid, data_hash):
    (root / "runs" / rid / "run_manifest.json").write_text(json.dumps({"data_hash": data_hash}), encoding="utf-8")


def test_latest_pair_never_mixes_two_versions_of_the_data(tmp_path):
    paths = Paths(repo=REPO, root=tmp_path, fixture=True)
    for rid, period, data in (("001_train", "train", "old"), ("002_validation", "validation", "old"),
                              ("003_validation", "validation", "new")):
        _run(tmp_path, rid, period, "aaa")
        _with_data(tmp_path, rid, data)
    tr, va = latest_pair(paths)                                   # 003 has no train run on its own data yet
    assert (tr["run_id"], va["run_id"]) == ("001_train", "002_validation")
    with pytest.raises(RunLookupError, match="same data"):
        latest_pair(paths, "003_validation")
    _run(tmp_path, "004_train", "train", "aaa")
    _with_data(tmp_path, "004_train", "new")
    tr, va = latest_pair(paths)
    assert (tr["run_id"], va["run_id"]) == ("004_train", "003_validation")


def test_a_run_records_the_data_and_is_not_reused_after_a_rebuild_changes_it(fx_pair, fx_cfg, monkeypatch):
    paths, tr, va = fx_pair
    now = data_fingerprint(paths)
    assert now and json.loads((tr["dir"] / "run_manifest.json").read_text(encoding="utf-8"))["data_hash"] == now
    assert reusable_pair(paths, fx_cfg) is not None and not is_stale(paths, va)
    monkeypatch.setattr("src.runs.data_fingerprint", lambda p: "after an override")
    assert reusable_pair(paths, fx_cfg) is None and is_stale(paths, va)


def test_backtest_refuses_a_panel_built_from_another_snapshot(fx_pair, fx_cfg):
    from src.engine import EngineError, load_dev_data

    paths, _, _ = fx_pair
    load_dev_data(fx_cfg, paths)
    other = fx_cfg.model_copy(update={"data": fx_cfg.data.model_copy(update={"snapshot_id": "20990101-other"})})
    with pytest.raises(EngineError, match="snapshot"):
        load_dev_data(other, paths)


def test_app_warns_when_the_shown_run_predates_the_data():
    from types import SimpleNamespace

    from src.app_model import BANNER_EXPLAIN, BANNER_STALE, banners

    ctx = SimpleNamespace(coverage={}, checks={"hand_trace_verified": True}, survivorship={}, data_stale=True)
    assert banners(ctx) == [BANNER_STALE] and BANNER_STALE in BANNER_EXPLAIN
    ctx.data_stale = False
    assert banners(ctx) == []
