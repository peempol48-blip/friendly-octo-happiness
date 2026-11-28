"""Proposal source (CLAUDE.md §12 step 2): MockAgent, Claude (Anthropic SDK) or GPT (OpenAI SDK).

A real LLM is used only when human_checks.yaml has agent_real_allowed: true AND the chosen provider's
key is in the environment (ANTHROPIC_API_KEY or OPENAI_API_KEY; a local .env is loaded into the
environment, never printed). Otherwise MockAgent returns config demo_default and says why.
No tools, JSON only (structured output against schemas/proposal.schema.json), up to 2 retries.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import jsonschema

from src.paths import REPO

PROPOSAL_SCHEMA = json.loads((REPO / "schemas" / "proposal.schema.json").read_text(encoding="utf-8"))
PROVIDERS = ("anthropic", "openai", "mock")
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
# USD per million tokens (input, output), standard rates, for the ledger and the per-call cap
PRICES = {
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6.2-astra": (8.0, 40.0), "gpt-6.2-sol": (2.0, 10.0), "gpt-6-luna": (0.10, 0.50),
}
UNKNOWN_PRICE = (10.0, 50.0)   # unknown model: assume an expensive one so the cost cap trips early
MAX_RETRIES = 2
MAX_OUTPUT_TOKENS = 16000

SYSTEM = (
    "You are a quantitative research assistant. You receive aggregated backtest tables (no tickers, no dates) "
    "for a factor portfolio on S&P 500 stocks. Propose exactly one experiment from the registry that changes "
    "one rule of the parent run. Reply with a single JSON object that matches the schema: parent_run_id, "
    "question, hypothesis, experiment {type, params}, period ('validation'), success_criterion ('G4'). "
    "State the hypothesis in words; do not quote any numbers in the question or hypothesis."
)


class ProposalError(Exception):
    def __init__(self, msg: str, cost: float = 0.0):
        super().__init__(msg)
        self.cost = cost   # USD already spent on the failed request


def price(model: str) -> tuple[float, float]:
    return PRICES.get(model, UNKNOWN_PRICE)


def strict_schema(s):
    """Structured-output schema: drop keywords outside the supported subset (lengths, $schema, title)."""
    if isinstance(s, dict):
        return {k: strict_schema(v) for k, v in s.items()
                if k not in ("$schema", "title", "minLength", "maxLength", "minItems", "maxItems")}
    if isinstance(s, list):
        return [strict_schema(v) for v in s]
    return s


_strip_schema = strict_schema  # backwards-compatible name


def parse_proposal(text: str) -> dict:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ProposalError(f"not JSON: {e}") from e
    try:
        jsonschema.validate(obj, PROPOSAL_SCHEMA)
    except jsonschema.ValidationError as e:
        raise ProposalError(f"schema: {e.message}") from e
    return obj


class MockAgent:
    name = "mock"
    provider = "mock"
    mock = True
    client = None
    model = None
    label = "MOCK AGENT (demo_default from config)"

    def __init__(self, why: str = "provider is mock"):
        self.why = why

    def propose(self, agent_input: dict, cfg) -> tuple[dict, float]:
        d = cfg.agent.demo_default
        return {
            "parent_run_id": agent_input["parent_run_id"],
            "question": "Does a hold buffer on both sleeves cut turnover without giving up net performance?",
            "hypothesis": ("Names that drop just below the top quintile are not worse bets, so keeping them "
                           "saves trading costs that outweigh the small loss of signal freshness."),
            "experiment": {"type": d.type, "params": dict(d.params)},
            "period": "validation",
            "success_criterion": "G4",
        }, 0.0


class JSONProposalAgent:
    """Shared loop: ask for a JSON object, validate it, retry up to MAX_RETRIES with the error.

    propose() is the agent demo's experiment proposal; the E5 miner calls ask_json() with its own schema."""

    provider = "?"
    family = "?"
    mock = False
    why = ""

    def __init__(self, client=None, model: str | None = None):
        self.client = client if client is not None else self._default_client()
        self.model = model

    @property
    def label(self) -> str:
        return f"{self.family} ({self.model})"

    def _default_client(self):
        raise NotImplementedError

    def _ask(self, model: str, messages: list, system: str = SYSTEM, schema: dict = PROPOSAL_SCHEMA,
             name: str = "experiment_proposal") -> tuple[str, int, int, bool]:
        """-> (text, input_tokens, output_tokens, refused)"""
        raise NotImplementedError

    def ask_json(self, cfg, payload: dict, schema: dict, system: str, validate, name: str,
                 max_usd: float) -> tuple[dict, float]:
        """Send payload as JSON; return (validate(text), USD cost). Raises ProposalError (with .cost)."""
        model = self.model or cfg.agent.model
        self.model = model
        pin, pout = price(model)
        messages = [{"role": "user", "content": json.dumps(payload, indent=1)}]
        cost, last = 0.0, None
        for _attempt in range(1 + MAX_RETRIES):
            text, tin, tout, refused = self._ask(model, messages, system=system, schema=schema, name=name)
            cost += (tin * pin + tout * pout) / 1e6
            if cost > max_usd:
                raise ProposalError(f"LLM cost {cost:.4f} USD exceeds the cap of {max_usd:.4f} USD", cost=cost)
            if refused:
                raise ProposalError(f"the model declined the request ({self.label})", cost=cost)
            try:
                return validate(text), cost
            except ProposalError as e:
                last = e
                messages = messages + [{"role": "assistant", "content": text or "(empty)"},
                                       {"role": "user", "content": f"That reply was invalid ({e}). "
                                        "Reply again with only the JSON object."}]
        raise ProposalError(f"no valid reply after {MAX_RETRIES} retries: {last}", cost=cost)

    def propose(self, agent_input: dict, cfg) -> tuple[dict, float]:
        try:
            return self.ask_json(cfg, agent_input, PROPOSAL_SCHEMA, SYSTEM, parse_proposal, "experiment_proposal",
                                 cfg.agent.max_usd_per_call)
        except ProposalError as e:
            if "exceeds the cap" in str(e):
                raise ProposalError(f"{e} (max_usd_per_call)", cost=e.cost) from e
            raise


class AnthropicAgent(JSONProposalAgent):
    """Claude through the Anthropic SDK: structured output, server-side refusal fallback on Sonnet/Opus 5.5."""

    name = "anthropic"
    provider = "anthropic"
    family = "Claude"

    def _default_client(self):
        import anthropic

        return anthropic.Anthropic()

    def _ask(self, model, messages, system=SYSTEM, schema=PROPOSAL_SCHEMA, name="experiment_proposal"):
        kw = {"model": model, "max_tokens": MAX_OUTPUT_TOKENS, "system": system, "messages": messages,
              "output_config": {"format": {"type": "json_schema", "schema": strict_schema(schema)}}}
        if model.startswith(("claude-sonnet-5-5", "claude-opus-5", "claude-fable")):
            kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        resp = self.client.beta.messages.create(**kw)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return text, resp.usage.input_tokens, resp.usage.output_tokens, resp.stop_reason == "refusal"


def resolve_provider(cfg, checks: dict, provider: str | None) -> tuple[str, str]:
    """-> (provider to use, reason). The reason explains a fall-back to the mock."""
    p = provider or cfg.agent.provider
    if p not in PROVIDERS:
        raise ValueError(f"unknown LLM provider {p!r}; choose one of {PROVIDERS}")
    if p == "mock":
        return "mock", "provider is mock"
    if checks.get("agent_real_allowed") is not True:
        return "mock", "agent_real_allowed is false in human_checks.yaml"
    if not os.environ.get(KEY_ENV[p]):
        return "mock", f"{KEY_ENV[p]} is not set (.env or environment)"
    return p, ""


def get_agent(cfg, checks: dict, load_env: bool = True, provider: str | None = None):
    if load_env:
        from dotenv import load_dotenv

        load_dotenv(Path(REPO) / ".env", override=False)
    p, why = resolve_provider(cfg, checks, provider)
    if p == "mock":
        return MockAgent(why=why)
    if p == "anthropic":
        return AnthropicAgent(model=cfg.agent.model)
    from src.agent.openai_llm import OpenAIAgent

    return OpenAIAgent(model=cfg.agent.openai_model)


def get_reviewer(agent, cfg):
    """The reviewer comes from the same provider as the proposer (mock rules for the mock)."""
    from src.agent.reviewer import AnthropicReviewer, MockReviewer

    if agent.provider == "anthropic":
        return AnthropicReviewer(cfg.agent.reviewer_model, client=agent.client)
    if agent.provider == "openai":
        from src.agent.openai_llm import OpenAIReviewer

        return OpenAIReviewer(cfg.agent.openai_reviewer_model, client=agent.client)
    return MockReviewer()
