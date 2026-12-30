"""M4 agent demo: check_memo, runner_guard, report hygiene, mock/real switch, reviewer, end-to-end."""

import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from src.agent.check_memo import check_rendered, check_template
from src.agent.llm import AnthropicAgent, MockAgent, ProposalError, get_agent
from src.agent.report import build_agent_input
from src.agent.reviewer import MockReviewer
from src.agent.runner import ProposalRejected, validate_proposal
from src.manifest import sha256_file
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import make_synthetic


@pytest.fixture(scope="module")
def agent_root(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage
    from src.engine import run_backtest

    root = tmp_path_factory.mktemp("agent")
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=lambda *_: None)
    build_coverage(fx_cfg, paths)
    tr = run_backtest(fx_cfg, paths, "train", log=lambda *_: None)
    va = run_backtest(fx_cfg, paths, "validation", log=lambda *_: None)
    return SimpleNamespace(paths=paths, train=tr, validation=va)


def _proposal(parent, **kw):
    p = {"parent_run_id": parent, "question": "Does a hold buffer cut sleeve turnover without losing net Sharpe?",
         "hypothesis": "Keeping holdings that stay in the top quarter of ranks trades less and nets more.",
         "experiment": {"type": "hold_buffer", "params": {"buffer": 0.25}},
         "period": "validation", "success_criterion": "G4"}
    p.update(kw)
    return p


# ---------------------------------------------------------------- check_memo
def test_check_template_rejects_stray_numbers_and_allows_labels():
    ok = "Q5-Q1 in E01 and E02; gate G4; buffer 0.25 (top 25%). Net Sharpe {{agent.net_sharpe_diff}}."
    assert check_template(ok, allowed=["0.25", "25%"]) == []
    bad = check_template("The strategy earned 12.5% a year {{agent.x}}", allowed=["0.25"])
    assert bad and "12.5" in bad[0]
    assert check_template("Sharpe 1.3", allowed=[]) != []
    assert check_template("2019 was good", allowed=[]) != []


def test_check_rendered_rejects_unresolved_placeholders():
    assert check_rendered("all good 0.31") == []
    assert check_rendered("left {{agent.missing}} here") != []


# ---------------------------------------------------------------- runner guard
def test_runner_accepts_registry_proposal(agent_root, fx_cfg):
    validate_proposal(fx_cfg, agent_root.paths, _proposal(agent_root.validation.run_id))


@pytest.mark.parametrize("change, why", [
    ({"experiment": {"type": "crash_filter", "params": {"buffer": 0.25}}}, "registry"),
    ({"experiment": {"type": "hold_buffer", "params": {"buffer": 0.5}}}, "registry"),
    ({"period": "holdout"}, "period"),
    ({"success_criterion": "G1"}, "schema"),
    ({"parent_run_id": "no-such-run"}, "parent"),
])
def test_runner_rejects_bad_proposals(agent_root, fx_cfg, change, why):
    with pytest.raises(ProposalRejected) as e:
        validate_proposal(fx_cfg, agent_root.paths, _proposal(agent_root.validation.run_id, **change))
    assert why in str(e.value).lower()


def test_runner_rejects_train_parent(agent_root, fx_cfg):
    with pytest.raises(ProposalRejected):
        validate_proposal(fx_cfg, agent_root.paths, _proposal(agent_root.train.run_id))


# ---------------------------------------------------------------- report hygiene
def test_agent_input_has_no_dates_tickers_or_prices(agent_root):
    from src.runs import load_metrics

    inp = build_agent_input(load_metrics(agent_root.train.run_dir), load_metrics(agent_root.validation.run_dir),
                            {"hold_buffer": [0.25, 0.30, 0.40]})
    text = json.dumps(inp)
    assert not re.search(r"\b(19|20)\d{2}-\d{2}(-\d{2})?\b", text)
    assert not re.search(r"\b(19|20)\d{2}Q[1-4]\b", text)
    scores = pd.read_parquet(agent_root.validation.run_dir / "scores.parquet")
    for tk in scores["id"].unique():
        assert f'"{tk}"' not in text
    assert inp["parent_run_id"] == agent_root.validation.run_id
    assert "E01" in text  # episodes are labelled, not dated


# ---------------------------------------------------------------- mock / real switch
def test_get_agent_uses_mock_unless_allowed_and_keyed(fx_cfg, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-used")
    assert isinstance(get_agent(fx_cfg, {"agent_real_allowed": False}, load_env=False), MockAgent)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert isinstance(get_agent(fx_cfg, {"agent_real_allowed": True}, load_env=False), MockAgent)


def test_mock_agent_returns_demo_default(fx_cfg):
    prop, cost = MockAgent().propose({"parent_run_id": "p1"}, fx_cfg)
    assert prop["experiment"] == {"type": "hold_buffer", "params": {"buffer": 0.25}}
    assert prop["period"] == "validation" and cost == 0.0


class _FakeMessages:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def create(self, **kw):
        self.calls += 1
        t = self.texts.pop(0)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=t)],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=200), model=kw["model"])


def test_anthropic_agent_retries_until_schema_valid(fx_cfg):
    good = json.dumps(_proposal("p1"))
    fake = SimpleNamespace(beta=SimpleNamespace(messages=_FakeMessages(["not json", '{"a": 1}', good])))
    prop, cost = AnthropicAgent(client=fake).propose({"parent_run_id": "p1"}, fx_cfg)
    assert prop["parent_run_id"] == "p1" and fake.beta.messages.calls == 3 and cost > 0
    bad = SimpleNamespace(beta=SimpleNamespace(messages=_FakeMessages(["x", "y", "z"])))
    with pytest.raises(ProposalError):
        AnthropicAgent(client=bad).propose({"parent_run_id": "p1"}, fx_cfg)


# ---------------------------------------------------------------- reviewer
def test_mock_reviewer_vetoes_overclaim_and_missing_caveat():
    from src.agent.memo import MEMO_TEMPLATE

    base = MEMO_TEMPLATE
    assert MockReviewer().review(base, {"G4": {"pass": False}})["veto"] is False
    over = base + "\nThis proves the buffer always works."
    r = MockReviewer().review(over, {"G4": {"pass": False}})
    assert r["veto"] and r["reason"] == "overclaim"
    nocav = base.split("## Caveats")[0]
    r2 = MockReviewer().review(nocav, {"G4": {"pass": False}})
    assert r2["veto"] and r2["reason"] == "missing_caveat"


# ---------------------------------------------------------------- end to end
def test_stale_agent_parent_rejected_before_proposing(agent_root, fx_cfg, monkeypatch):
    from src.agent.runner import run_agent_demo

    monkeypatch.setattr("src.runs.data_fingerprint", lambda _: "rebuilt")
    with pytest.raises(ProposalRejected, match="current data"):
        run_agent_demo(fx_cfg, agent_root.paths, checks={}, agent=object())


def test_config_change_requires_new_baselines(agent_root, fx_cfg):
    from src.agent.runner import run_agent_demo

    changed = fx_cfg.model_copy(update={"seed": fx_cfg.seed + 1})
    with pytest.raises(ProposalRejected, match="current data"):
        run_agent_demo(changed, agent_root.paths, checks={}, agent=object())


def test_unverified_parent_rejected_before_proposing(agent_root, fx_cfg, monkeypatch):
    from src.agent.runner import run_agent_demo

    monkeypatch.setattr("src.agent.runner.sha256_file", lambda _: "mismatch")
    with pytest.raises(ProposalRejected, match="unverified"):
        run_agent_demo(fx_cfg, agent_root.paths, checks={}, agent=object())


def test_agent_requires_same_holding_months(tmp_path, fx_cfg):
    from src.agent.runner import compute_vs_parent

    for i, name in enumerate(("base", "variant")):
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame(dict(date=pd.date_range("2018-01-31", periods=5 + i, freq="ME"), method="static",
                          cost_bps=fx_cfg.costs_bps.base, haircut="base", excess=0.01)).to_parquet(
            d / "monthly_returns.parquet")
    with pytest.raises(ProposalRejected, match="holding months"):
        compute_vs_parent(fx_cfg, tmp_path / "base", tmp_path / "variant")


def test_agent_demo_end_to_end(agent_root, fx_cfg):
    from src.agent.runner import run_agent_demo
    from src.ledger import read_ledger

    out = run_agent_demo(fx_cfg, agent_root.paths, checks={"agent_real_allowed": False}, log=lambda *_: None)
    d = out.run_dir
    assert out.mock is True
    manifest = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
    assert {"metrics.json", "memo.md", "g4.json", "review.json", "proposal.json",
            "monthly_returns.parquet"} <= set(manifest["outputs"])
    assert all(sha256_file(d / k) == v for k, v in manifest["outputs"].items())
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    assert m["experiment"]["type"] == "hold_buffer" and m["parent_run_id"] == agent_root.validation.run_id
    vp = m["vs_parent"]
    assert vp["method"] == "static" and len(vp["halves"]) == 2 and vp["p_one_sided"] is not None
    memo = (d / "memo.md").read_text(encoding="utf-8")
    assert "{{" not in memo and "MOCK AGENT" in memo
    for key in ("bps per year", "gross return given up", "net result"):
        assert key in memo.lower()
    assert json.loads((d / "review.json").read_text(encoding="utf-8"))["veto"] in (True, False)
    g4 = json.loads((d / "g4.json").read_text(encoding="utf-8"))
    assert "pass" in g4
    led = read_ledger(agent_root.paths.ledger)
    rows = led[led["run_id"] == out.run_id]
    assert len(rows) == 7 and set(rows["actor"]) == {"agent"} and set(rows["parent_run_id"]) == {m["parent_run_id"]}
    # a second session proposes the same demo experiment: duplicate and over budget -> rejected, ledgered
    with pytest.raises(ProposalRejected):
        run_agent_demo(fx_cfg, agent_root.paths, checks={"agent_real_allowed": False}, log=lambda *_: None)
    led = read_ledger(agent_root.paths.ledger)
    assert (led["status"] == "rejected").sum() == 1
