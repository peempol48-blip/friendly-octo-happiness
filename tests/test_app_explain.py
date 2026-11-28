"""The app explains itself: every displayed column has a Thai label and help text, verdict sentences quote
metrics.json exactly, and the page says which parts use real data and which are simulated."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.app_model import (
    GLOSSARY,
    MEMBER_COLUMNS,
    agent_table,
    column_spec,
    factor_tables,
    fmt_value,
    lookup,
    method_tables,
    source_rows,
    verdicts,
)
from src.paths import REPO

THAI = re.compile(r"[฀-๿]")


@pytest.fixture(scope="module")
def runs(tmp_path_factory, fx_cfg):
    from src.agent.runner import run_agent_demo
    from src.data.build_panel import build
    from src.data.coverage import build_coverage
    from src.engine import run_backtest
    from src.gates import evaluate_gates
    from src.paths import Paths
    from src.runs import load_metrics
    from tests.fixtures.make_synthetic import make_synthetic

    root = tmp_path_factory.mktemp("explain")
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=lambda *_: None)
    build_coverage(fx_cfg, paths)
    tr = run_backtest(fx_cfg, paths, "train", log=lambda *_: None)
    va = run_backtest(fx_cfg, paths, "validation", log=lambda *_: None)
    ag = run_agent_demo(fx_cfg, paths, checks={"agent_real_allowed": False}, log=lambda *_: None)
    mt, mv = load_metrics(tr.run_dir), load_metrics(va.run_dir)
    return SimpleNamespace(paths=paths, train=mt, validation=mv, variant=load_metrics(ag.run_dir),
                           gates=evaluate_gates(fx_cfg, mt, mv), g4=json.loads((ag.run_dir / "g4.json").read_text()))


def test_every_displayed_column_has_thai_label_help_and_format(runs):
    m = runs.validation
    tables = factor_tables(m) + method_tables(m) + [agent_table(runs.variant, m)]
    cols = {c for tb in tables for c in tb.df.columns} | set(MEMBER_COLUMNS)
    for c in cols:
        label, kind, help_text = column_spec(c)
        assert label and help_text, c
        assert THAI.search(help_text), (c, help_text)
        assert kind in ("pct", "num2", "num3", "int", "bps", "text", "bool"), (c, kind)


def test_fmt_value():
    assert fmt_value("pct", 0.01234) == "1.23%"
    assert fmt_value("num2", 1.2345) == "1.23"
    assert fmt_value("num3", 0.98765) == "0.988"
    assert fmt_value("bps", 40.75) == "40.8 bps"
    assert fmt_value("int", 12.0) == "12"
    assert fmt_value("num2", None) == "n/a"


def test_verdicts_quote_metrics_exactly_and_follow_the_gates(runs, fx_cfg):
    vs = verdicts(runs.train, runs.validation, runs.gates, runs.g4, fx_cfg, variant=runs.variant)
    keys = [v["key"] for v in vs]
    assert keys == ["G0", "G1_mom", "G1_lv", "G3a", "G3b", "G4"]
    src = {"train": runs.train, "validation": runs.validation, "variant": runs.variant}
    for v in vs:
        assert THAI.search(v["question"]) and v["evidence"]
        for run, path, kind in v["values"]:
            assert fmt_value(kind, lookup(src[run], path)) in v["evidence"], (v["key"], path)
    g1 = next(v for v in vs if v["key"] == "G1_mom")
    assert g1["ok"] is runs.gates["G1"]["mom"]["pass"]
    g3b = next(v for v in vs if v["key"] == "G3b")
    assert g3b["ok"] is any(runs.gates["G3b"][d]["pass"] for d in runs.gates["G3b"])
    no_gates = verdicts(runs.train, runs.validation, None, None, fx_cfg)
    assert all(v["ok"] is None for v in no_gates if v["key"] != "G0")
    assert "gates" in next(v for v in no_gates if v["key"] == "G1_mom")["answer"]


def test_source_rows_say_what_is_real_and_what_is_simulated(runs):
    fx = source_rows(fixture=True, snapshot_id="fixture", data_end="2021-12-31", agent_mock=True,
                     agent_source="MOCK AGENT", holdout_open=False)
    real = source_rows(fixture=False, snapshot_id="20261127-e9c8ef10", data_end="2026-11-25", agent_mock=False,
                       agent_source="GPT (gpt-6.2-sol)", holdout_open=False)
    text_fx = json.dumps(fx, ensure_ascii=False)
    text_real = json.dumps(real, ensure_ascii=False)
    assert "จำลอง" in text_fx and "Yahoo" not in text_fx
    assert "Yahoo" in text_real and "20261127-e9c8ef10" in text_real and "GPT (gpt-6.2-sol)" in text_real
    mock_row = [r for r in source_rows(fixture=False, snapshot_id="s", data_end="d", agent_mock=True,
                                       agent_source="MOCK AGENT", holdout_open=False) if "Agent" in r["part"]][0]
    assert "MOCK" in mock_row["data"]
    hold = [r for r in real if "Holdout" in r["part"]][0]
    assert "ปิดผนึก" in hold["data"]


def test_glossary_terms_are_in_the_explainer_document():
    doc = (Path(REPO) / "docs" / "EXPLAINER_TH.md").read_text(encoding="utf-8")
    assert len(GLOSSARY) >= 20
    for term, meaning in GLOSSARY:
        assert term in doc, term
        assert THAI.search(meaning), term


# ----------------------------------------------------------------------------- plain-language layer (newcomer app)
def _flipped(runs, ok: bool):
    import copy

    gates = copy.deepcopy(runs.gates)
    for f in ("mom", "lv"):
        gates["G1"][f]["pass"] = ok
    gates["G3a"]["pass"] = ok
    for d in gates["G3b"]:
        gates["G3b"][d]["pass"] = ok
    train = copy.deepcopy(runs.train)
    train["g0"]["pass"] = ok
    return train, gates, {**runs.g4, "pass": ok}


def test_verdicts_have_plain_question_and_answer_without_digits(runs, fx_cfg):
    with_gates = verdicts(runs.train, runs.validation, runs.gates, runs.g4, fx_cfg, variant=runs.variant)
    no_gates = verdicts(runs.train, runs.validation, None, None, fx_cfg)
    for v in with_gates + no_gates:
        assert v["plain_q"] and v["plain_a"], v["key"]
        assert THAI.search(v["plain_q"]) and THAI.search(v["plain_a"]), v["key"]
        assert re.search(r"\d", v["plain_q"] + v["plain_a"]) is None, (v["key"], v["plain_a"])
    assert all("ยังไม่ได้ตัดสิน" in v["plain_a"] for v in no_gates if v["key"] != "G0")


def test_plain_answers_follow_the_gate_result(runs, fx_cfg):
    out = {}
    for ok in (True, False):
        train, gates, g4 = _flipped(runs, ok)
        out[ok] = {v["key"]: v for v in verdicts(train, runs.validation, gates, g4, fx_cfg, variant=runs.variant)}
    for key in ("G0", "G1_mom", "G1_lv", "G3a", "G3b", "G4"):
        assert out[True][key]["ok"] is True and out[False][key]["ok"] is False, key
        assert out[True][key]["plain_q"] == out[False][key]["plain_q"], key
        assert out[True][key]["plain_a"] != out[False][key]["plain_a"], key
        assert "ยังไม่ได้ตัดสิน" not in out[True][key]["plain_a"] + out[False][key]["plain_a"], key


def test_source_rows_name_the_new_tabs():
    from src.app_model import MINING_TAB

    assert MINING_TAB == "AI หาสูตรใหม่"
    rows = source_rows(fixture=False, snapshot_id="s", data_end="d", agent_mock=False, agent_source="x",
                       holdout_open=False, mining_mock=False)
    text = json.dumps(rows, ensure_ascii=False)
    for name in ("ดูทีละเดือน", "ปรับตามตลาดช่วยไหม", "AI ลองเปลี่ยนกฎ", MINING_TAB):
        assert name in text, name
    assert "แท็บ 1" not in text and "แท็บ 4" not in text
