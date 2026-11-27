import json

from src.paths import REPO, Paths
from src.runs import latest_pair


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
