"""E7 app: the research tab, the "not testable" labels and the post hoc panel show what the files say."""

import json
import math
import re

import pytest

from src.app_model import BANNER_SURVIVOR, column_spec, lookup, posthoc_table, research_view
from src.app_text import RESEARCH_TAB
from src.data.survivorship import LABEL_TH
from src.paths import REPO, Paths
from src.research.loop import run_research
from tests.test_research_loop import _roles

THAI = re.compile(r"[฀-๿]")
QUIET = lambda *_: None  # noqa: E731


@pytest.fixture(scope="module")
def app_session(fx_pair, fx_cfg):
    paths, tr, va = fx_pair
    d = run_research(fx_cfg, paths, {}, roles=_roles(["ts_max(ret, 8) - ts_max(ret, 13)", "ts_rank(adj_low, 9)",
                                                      "ts_max(ret, 8)-ts_max(ret,13)"]), log=QUIET)
    return paths, tr, va, d


def _run_app(paths, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    monkeypatch.setenv("FACTOR_LAB_APP_SOURCE", "fixture")
    at = AppTest.from_file(str(REPO / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _texts(at):
    out = []
    for group in (at.markdown, at.caption, at.warning, at.info, at.error):
        out += [str(e.value) for e in group]
    return out


def test_every_research_cell_equals_its_source_file(app_session):
    paths, _tr, va, d = app_session
    rv = research_view(paths)
    assert rv.session["session_id"] == d.name and rv.mock is True
    assert rv.report_md.startswith("# Factor research report") and "Round 1" in rv.lessons
    events = [json.loads(x) for x in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    tl = rv.timeline
    assert len(tl.df) == len(events) and list(tl.df["formula"].fillna("")) == [e.get("formula", "") for e in events]
    for i in range(len(tl.df)):
        ref = tl.paths.iloc[i]["round"]
        assert ref == f"research/{d.name}/trace.jsonl@{i}#round" and tl.df.iloc[i]["round"] == events[i]["round"]
    assert set(rv.steps.df["step"]) == set(rv.session["steps"])
    assert dict(zip(rv.steps.df["step"], rv.steps.df["status"], strict=True)) == \
        {k: v["status"] for k, v in rv.session["steps"].items()}
    pt = posthoc_table(va["dir"])
    src = json.loads((va["dir"] / "diagnostics_posthoc.json").read_text(encoding="utf-8"))
    checked = 0
    for i in range(len(pt.df)):
        for c in ("train", "validation"):
            ref = pt.paths.iloc[i][c]
            want, got = lookup(src, ref), pt.df.iloc[i][c]
            assert (want is None and math.isnan(got)) or float(got) == float(want), (i, c, ref)
            checked += 1
    assert checked >= 16


def test_research_columns_have_thai_labels(app_session):
    paths, _tr, va, _d = app_session
    rv = research_view(paths)
    for tb in (rv.timeline, rv.steps, posthoc_table(va["dir"])):
        for c in tb.df.columns:
            label, kind, help_text = column_spec(c)
            assert label and THAI.search(help_text) and help_text != "ไม่มีคำอธิบาย", (tb.key, c)
            assert kind in ("pct", "num2", "num3", "int", "bps", "text", "bool"), (c, kind)


def test_app_renders_the_research_tab_and_the_posthoc_panel(app_session, monkeypatch):
    paths, _tr, _va, _d = app_session
    at = _run_app(paths, monkeypatch)
    assert RESEARCH_TAB in [t.label for t in at.tabs]
    rv = research_view(paths)
    frames = [d.value for d in at.dataframe]
    assert any(list(f.columns) == list(rv.timeline.df.columns) and len(f) == len(rv.timeline.df) for f in frames)
    assert any(list(f.columns) == list(rv.steps.df.columns) for f in frames)
    texts = _texts(at)
    assert any("MOCK" in t and "วงจรวิจัย" in t for t in texts)
    assert any("Factor research report" in t for t in texts)
    assert any("คิดเพิ่มหลังเห็นผล" in t for t in texts)                       # the post hoc panel carries its label
    assert any(list(f.columns) == ["รายการ", "train", "validation"] for f in frames)


def test_testability_label_shown_beside_g1_and_g5(app_session, monkeypatch):
    paths, _tr, _va, _d = app_session
    p = paths.reports / "survivorship.json"
    keep = p.read_bytes()
    try:
        s = json.loads(keep)
        assert not any(LABEL_TH in t for t in _texts(_run_app(paths, monkeypatch)))     # not flagged: no label
        p.write_text(json.dumps({**s, "survivor_only": True}), encoding="utf-8")
        texts = _texts(_run_app(paths, monkeypatch))
        assert sum(LABEL_TH in t for t in texts) >= 2                                   # beside G1 and beside G5
        assert any(BANNER_SURVIVOR in t for t in texts)
    finally:
        p.write_bytes(keep)


def test_app_without_a_research_session_says_how_to_start(app_session, monkeypatch, tmp_path):
    import src.app_model as am

    paths, _tr, _va, _d = app_session
    empty = research_view(Paths(repo=REPO, root=tmp_path, fixture=True))
    assert empty.session is None and empty.timeline is None and empty.report_md == ""
    monkeypatch.setattr(am, "research_view", lambda _paths: empty)
    texts = _texts(_run_app(paths, monkeypatch))
    assert any("start_lab.bat research" in t for t in texts)
