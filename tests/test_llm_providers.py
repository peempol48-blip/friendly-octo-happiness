"""Agent LLM providers: Claude (Anthropic SDK) and GPT (OpenAI SDK), with MockAgent as the safe default."""

import json
from types import SimpleNamespace

import pytest

from src.agent.llm import AnthropicAgent, MockAgent, ProposalError, get_agent, get_reviewer
from src.agent.openai_llm import OpenAIAgent, OpenAIReviewer
from src.agent.reviewer import AnthropicReviewer, MockReviewer

ALLOWED = {"agent_real_allowed": True}


def _proposal(parent="p1"):
    return {"parent_run_id": parent, "question": "Does a hold buffer cut turnover without losing net Sharpe?",
            "hypothesis": "Keeping names that stay near the top trades less and nets more after costs.",
            "experiment": {"type": "hold_buffer", "params": {"buffer": 0.25}},
            "period": "validation", "success_criterion": "G4"}


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return monkeypatch


# ---------------------------------------------------------------- choosing the provider
def test_mock_unless_real_calls_are_allowed(fx_cfg, clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    clean_env.setenv("OPENAI_API_KEY", "sk-test")
    a = get_agent(fx_cfg, {"agent_real_allowed": False}, load_env=False, provider="openai")
    assert isinstance(a, MockAgent) and "agent_real_allowed" in a.why


def test_anthropic_and_openai_need_their_own_key(fx_cfg, clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert isinstance(get_agent(fx_cfg, ALLOWED, load_env=False, provider="anthropic"), AnthropicAgent)
    m = get_agent(fx_cfg, ALLOWED, load_env=False, provider="openai")
    assert isinstance(m, MockAgent) and "OPENAI_API_KEY" in m.why
    clean_env.setenv("OPENAI_API_KEY", "sk-test")
    g = get_agent(fx_cfg, ALLOWED, load_env=False, provider="openai")
    assert isinstance(g, OpenAIAgent) and g.model == fx_cfg.agent.openai_model


def test_provider_defaults_to_config_and_mock_is_explicit(fx_cfg, clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-test")
    assert fx_cfg.agent.provider in ("anthropic", "openai", "mock")
    cfg = fx_cfg.model_copy(update={"agent": fx_cfg.agent.model_copy(update={"provider": "openai"})})
    assert isinstance(get_agent(cfg, ALLOWED, load_env=False), OpenAIAgent)
    m = get_agent(cfg, ALLOWED, load_env=False, provider="mock")
    assert isinstance(m, MockAgent) and "mock" in m.why
    with pytest.raises(ValueError):
        get_agent(cfg, ALLOWED, load_env=False, provider="gemini")


def test_reviewer_follows_the_agent(fx_cfg, clean_env):
    assert isinstance(get_reviewer(MockAgent(), fx_cfg), MockReviewer)
    fake = SimpleNamespace()
    r = get_reviewer(OpenAIAgent(client=fake, model="gpt-6.2-sol"), fx_cfg)
    assert isinstance(r, OpenAIReviewer) and r.name == fx_cfg.agent.openai_reviewer_model
    r2 = get_reviewer(AnthropicAgent(client=fake), fx_cfg)
    assert isinstance(r2, AnthropicReviewer) and r2.name == fx_cfg.agent.reviewer_model


# ---------------------------------------------------------------- GPT client
def _resp(text=None, refusal=None, status="completed"):
    item = SimpleNamespace(type="refusal", refusal=refusal) if refusal else SimpleNamespace(type="output_text", text=text)
    return SimpleNamespace(status=status, output_text=text or "",
                           output=[SimpleNamespace(type="message", content=[item])],
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
                           incomplete_details=None)


class _FakeResponses:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return self.replies.pop(0)


def test_openai_agent_uses_strict_json_schema_and_retries(fx_cfg):
    fake = SimpleNamespace(responses=_FakeResponses([_resp("not json"), _resp('{"a": 1}'),
                                                      _resp(json.dumps(_proposal()))]))
    agent = OpenAIAgent(client=fake, model="gpt-6.2-sol")
    prop, cost = agent.propose({"parent_run_id": "p1"}, fx_cfg)
    assert prop["experiment"]["params"]["buffer"] == 0.25
    calls = fake.responses.calls
    assert len(calls) == 3 and calls[0]["model"] == "gpt-6.2-sol"
    fmt = calls[0]["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True and fmt["name"]
    assert fmt["schema"]["additionalProperties"] is False and "minLength" not in json.dumps(fmt["schema"])
    assert "max_output_tokens" in calls[0] and calls[0]["instructions"]
    assert cost == pytest.approx(3 * (1000 * 2.0 + 200 * 10.0) / 1e6)
    assert agent.label == "GPT (gpt-6.2-sol)" and agent.mock is False


def test_openai_agent_refusal_and_truncation_are_errors(fx_cfg):
    refused = SimpleNamespace(responses=_FakeResponses([_resp(refusal="no")]))
    with pytest.raises(ProposalError, match="declined"):
        OpenAIAgent(client=refused, model="gpt-6.2-sol").propose({"parent_run_id": "p1"}, fx_cfg)
    cut = SimpleNamespace(responses=_FakeResponses([_resp('{"a"', status="incomplete")] * 3))
    with pytest.raises(ProposalError):
        OpenAIAgent(client=cut, model="gpt-6.2-sol").propose({"parent_run_id": "p1"}, fx_cfg)


def test_openai_reviewer_can_only_veto_and_fails_closed():
    ok = SimpleNamespace(responses=_FakeResponses([_resp(json.dumps({"veto": False, "reason": None, "note": "fine"}))]))
    assert OpenAIReviewer("gpt-6-luna", client=ok).review("memo", {})["veto"] is False
    veto = SimpleNamespace(responses=_FakeResponses([_resp(json.dumps({"veto": True, "reason": "cherry_pick",
                                                                       "note": "one half only"}))]))
    assert OpenAIReviewer("gpt-6-luna", client=veto).review("memo", {})["reason"] == "cherry_pick"
    bad = SimpleNamespace(responses=_FakeResponses([_resp("garbage")]))
    assert OpenAIReviewer("gpt-6-luna", client=bad).review("memo", {})["veto"] is True
    refused = SimpleNamespace(responses=_FakeResponses([_resp(refusal="no")]))
    assert OpenAIReviewer("gpt-6-luna", client=refused).review("memo", {})["veto"] is True


def test_claude_agent_label(fx_cfg):
    assert AnthropicAgent(client=SimpleNamespace(), model="claude-sonnet-5-5").label == "Claude (claude-sonnet-5-5)"
