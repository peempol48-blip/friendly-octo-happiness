import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.eval.walkforward import verified_result, walk_forward
from tools.readiness_ai import FEATURES, detect, verify_rollup


def test_point_in_time_detector_no_future_leakage():
    x = pd.DataFrame(np.zeros((66, 5)), columns=FEATURES, index=pd.date_range("2001-01-31", periods=66, freq="ME"))
    x.iloc[48, 2] = -150
    result = detect(x)
    assert result.flag.sum() == 1 and result.iloc[12].flag
    assert result.iloc[12].feature == "lv_change" and result.iloc[12].history == 48
    x.iloc[49:] = 500
    pd.testing.assert_frame_equal(result.iloc[:13], detect(x).iloc[:13])
    with pytest.raises(ValueError):
        detect(x.iloc[:36])
    x.iloc[40, 0] = np.nan
    with pytest.raises(ValueError):
        detect(x)


def test_refuses_mismatched_rollup():
    dates = pd.date_range("2006-12-31", periods=13, freq="ME")
    d = pd.DataFrame(dict(decision=dates[:-1], holding=dates[1:], year=2007, method="static",
                          net=0.01, static=0.01, conditional=np.nan, train_n=2))
    a = pd.DataFrame([dict(year=2007, method="static", train_end=dates[0], test_start=dates[1],
                           test_return=1.01**12-1, static_return=1.01**12-1, matched=0)])
    verify_rollup(a, d)
    with pytest.raises(ValueError):
        verify_rollup(a, d.assign(net=0.02))
    with pytest.raises(ValueError):
        verify_rollup(a, d.assign(conditional=0.03))


def test_corrupt_saved_choice_refused(tmp_path, fx_pair, fx_cfg):
    import shutil

    paths, tr, va = fx_pair
    saved = walk_forward(fx_cfg, paths, tr, va)
    copied = tmp_path / "copy"
    shutil.copytree(saved["dir"], copied)
    other = SimpleNamespace(runs=tmp_path, processed=paths.processed, ledger=paths.ledger, data=paths.data)
    from src.eval.walkforward import wf_dir
    target = wf_dir(other, tr, va)
    target.parent.mkdir()
    copied.rename(target)
    assert verified_result(fx_cfg, other, tr, va)["chosen"] == saved["chosen"]
    p = target / "result.json"
    bad = json.loads(p.read_text(encoding="utf8"))
    bad["gate"]["pass"] = not bad["gate"]["pass"]
    p.write_text(json.dumps(bad), encoding="utf8")
    with pytest.raises(ValueError, match="manifest mismatch|does not reproduce"):
        walk_forward(fx_cfg, other, tr, va)


def test_app_environment_never_resets_unrelated_keys(monkeypatch):
    import os

    from tools.lab_check import app_environment

    monkeypatch.setenv("FACTOR_LAB_APP_SOURCE", "fixture")
    monkeypatch.setenv("AI_TEST_UNRELATED", "before")
    with app_environment():
        assert os.environ["FACTOR_LAB_APP_SOURCE"] == "real"
        os.environ["AI_TEST_UNRELATED"] = "updated"
    assert os.environ["AI_TEST_UNRELATED"] == "updated"
    assert os.environ["FACTOR_LAB_APP_SOURCE"] == "fixture"
