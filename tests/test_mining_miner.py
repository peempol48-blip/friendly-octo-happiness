"""E5 miner: mock and LLM rounds, what the miner sees, malformed replies, the session budget."""

import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from src.agent.llm import AnthropicAgent, ProposalError
from src.ledger import read_ledger
from src.mining.miner import LLMMiner, build_miner_input, parse_factors, run_mining
from src.mining.pipeline import evaluate_expressions
from src.mining.store import load_candidates
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import make_synthetic

QUIET = {"log": lambda *_: None, "load_env": False}
ALLOWED = {"agent_real_allowed": True}


@pytest.fixture(scope="module")
def mroot(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    root = tmp_path_factory.mktemp("mine")
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=lambda *_: None)
    build_coverage(fx_cfg, paths)
    return paths


def _session(d):
    return json.loads((d / "session.json").read_text(encoding="utf-8"))


def _rows(paths, d):
    led = read_ledger(paths.ledger)
    return led[led["run_id"].astype(str).str.startswith(d.name + "_")]


class _FakeMessages:
    def __init__(self, texts, out_tokens=200):
        self.texts = list(texts)
        self.out_tokens = out_tokens
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=self.texts.pop(0))],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=self.out_tokens))


def _reply(*exprs):
    return json.dumps({"factors": [{"hypothesis": "Short-term losers tend to bounce back over the next month.",
                                    "expression": e,
                                    "rationale": "Liquidity providers are paid for absorbing selling pressure."}
                                   for e in exprs]})


def _llm_miner(texts, out_tokens=200):
    fake = SimpleNamespace(beta=SimpleNamespace(messages=_FakeMessages(texts, out_tokens)))
    return LLMMiner(AnthropicAgent(client=fake, model="claude-sonnet-5-5")), fake.beta.messages


def test_mock_run_writes_every_candidate_and_ledger_row(mroot, fx_cfg):
    d = run_mining(fx_cfg, mroot, {}, provider="mock", **QUIET)
    cands = pd.read_csv(d / "candidates.csv")
    k = fx_cfg.mining.rounds * fx_cfg.mining.per_round
    assert list(cands["expr"]) == list(fx_cfg.mining.mock_expressions)[:k]
    rows = _rows(mroot, d)
    assert len(rows) == len(cands) and set(rows["experiment_type"]) == {"mined_factor"}
    assert set(rows["actor"]) == {"agent"}
    s = _session(d)
    assert s["mock"] is True and "MOCK" in s["source"] and s["n_candidates"] == len(cands)
    d2 = run_mining(fx_cfg, mroot, {}, provider="mock", **QUIET)   # nothing new left to propose
    s2 = _session(d2)
    assert s2["n_candidates"] == 0 and "no untried" in s2["stopped"] and len(_rows(mroot, d2)) == 0


def test_miner_input_has_no_dates_tickers_or_later_periods(mroot, fx_cfg):
    evaluate_expressions(fx_cfg, mroot, [{"expr": "ts_zscore(volume, 21)"}], actor="human", log=lambda *_: None)
    hist = load_candidates(mroot, fx_cfg.data.snapshot_id)
    inp = build_miner_input(hist, fx_cfg)
    text = json.dumps(inp)
    assert not re.search(r"\d{4}-\d{2}-\d{2}", text) and not re.search(r"\b(19|20)\d{2}\b", text)
    ids = set(pd.read_parquet(mroot.processed / "universe.parquet")["id"].astype(str))
    assert not ids & set(re.findall(r"[A-Za-z0-9_.-]+", text))
    assert "validation" not in text.lower() and "holdout" not in text.lower()
    assert inp["n_formulas"] == fx_cfg.mining.per_round and inp["tried"]
    assert {"expression", "status", "ic_t", "passed_g5"} <= set(inp["tried"][-1])
    assert {"Momentum", "Low Vol"} == {b["name"] for b in inp["base_factors"]}


def test_parse_factors_rejects_bad_replies(fx_cfg):
    assert parse_factors(_reply("-ts_sum(ret, 21)"), fx_cfg)["factors"][0]["expression"] == "-ts_sum(ret, 21)"
    with pytest.raises(ProposalError, match="not JSON"):
        parse_factors("nope", fx_cfg)
    with pytest.raises(ProposalError, match="schema"):
        parse_factors(json.dumps({"factors": [{"expression": "ret"}]}), fx_cfg)
    with pytest.raises(ProposalError, match="too many"):
        parse_factors(_reply(*["ret"] * (fx_cfg.mining.per_round + 1)), fx_cfg)


def test_malformed_unknown_operator_and_failed_round_are_ledgered(mroot, fx_cfg):
    texts = ["not json", _reply("nope(ret)"),            # round 1: retry, then a formula the parser rejects
             "x", "y", "z",                              # round 2: no valid reply after the retries
             _reply("-ts_mean(ret, 10) + rank(ret)")]  # round 3: valid
    miner, fake = _llm_miner(texts)
    d = run_mining(fx_cfg, mroot, ALLOWED, miner=miner, rounds=3, **QUIET)
    cands = pd.read_csv(d / "candidates.csv")
    assert list(cands["status"]) == ["rejected", "evaluated"] and "unknown operator" in cands.iloc[0]["reason"]
    rows = _rows(mroot, d)
    assert list(rows["experiment_type"]) == ["mined_factor", "mined_factor_llm_error", "mined_factor"]
    assert (pd.to_numeric(rows["llm_cost_usd"]) > 0).all()
    s = _session(d)
    assert s["rounds_done"] == 3 and s["mock"] is False and s["spent_usd"] > 0 and s["stopped"] == "rounds done"
    sent = json.loads(fake.calls[-1]["messages"][0]["content"])
    assert any(t["expression"] == "nope(ret)" for t in sent["tried"])  # the miner learns from rejections
    assert fake.calls[0]["output_config"]["format"]["type"] == "json_schema"


def test_budget_stops_the_session(mroot, fx_cfg):
    # 1000 in + 60000 out tokens at Sonnet prices = 0.602 USD per call; the fixture cap is 1.00 USD
    miner, _ = _llm_miner([_reply(f"-ts_mean(ret, {w})") for w in (3, 4, 6, 7, 8)], out_tokens=60_000)
    d = run_mining(fx_cfg, mroot, ALLOWED, miner=miner, rounds=5, **QUIET)
    s = _session(d)
    assert s["stopped"].startswith("budget") and s["rounds_done"] == 2
    assert s["spent_usd"] >= fx_cfg.mining.max_usd_per_session
    assert list(_rows(mroot, d)["experiment_type"]) == ["mined_factor", "mined_factor_llm_error"]


def test_cli_mine_run_mock_fixture(mroot, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(mroot.root))
    r = CliRunner().invoke(app, ["mine", "run", "--provider", "mock", "--fixture"])
    assert r.exit_code == 0, r.output
    assert "MOCK MINER" in r.output and "stopped:" in r.output


def test_miner_input_states_the_unit_rule(fx_cfg):
    rules = " ".join(build_miner_input(pd.DataFrame(columns=["expr", "status", "period"]), fx_cfg)["language"]["rules"])
    assert "unitless" in rules and "ratio" in rules
