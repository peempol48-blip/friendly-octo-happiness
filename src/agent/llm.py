"""Proposal source (CLAUDE.md §12 step 2): MockAgent, or Claude through the Anthropic SDK.

The real agent is used only when human_checks.yaml has agent_real_allowed: true AND an
ANTHROPIC_API_KEY is in the environment (a local .env is loaded into the environment, never printed).
No tools, JSON only (structured output), validated against schemas/proposal.schema.json, up to 2 retries.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import jsonschema

from src.paths import REPO

PROPOSAL_SCHEMA = json.loads((REPO / "schemas" / "proposal.schema.json").read_text(encoding="utf-8"))
# USD per million tokens (input, output) for cost accounting in the ledger
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.0, 20.0)}
MAX_RETRIES = 2

SYSTEM = (
    "You are a quantitative research assistant. You receive aggregated backtest tables (no tickers, no dates) "
    "for a factor portfolio on S&P 500 stocks. Propose exactly one experiment from the registry that changes "
    "one rule of the parent run. Reply with a single JSON object that matches the schema: parent_run_id, "
    "question, hypothesis, experiment {type, params}, period ('validation'), success_criterion ('G4'). "
    "State the hypothesis in words; do not quote any numbers in the question or hypothesis."
)


class ProposalError(Exception):
    pass


def _strip_schema(s):
    """Structured-output schema: drop keywords outside the supported subset (lengths, $schema, title)."""
    if isinstance(s, dict):
        return {k: _strip_schema(v) for k, v in s.items() if k not in ("$schema", "title", "minLength", "maxLength")}
    if isinstance(s, list):
        return [_strip_schema(v) for v in s]
    return s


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
    mock = True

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


class AnthropicAgent:
    name = "anthropic"
    mock = False

    def __init__(self, client=None, model: str | None = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model

    def propose(self, agent_input: dict, cfg) -> tuple[dict, float]:
        model = self.model or cfg.agent.model
        pin, pout = PRICES.get(model, (10.0, 50.0))
        messages = [{"role": "user", "content": json.dumps(agent_input, indent=1)}]
        cost, last = 0.0, None
        for _attempt in range(1 + MAX_RETRIES):
            kw = {"model": model, "max_tokens": 16000, "system": SYSTEM, "messages": messages,
                  "output_config": {"format": {"type": "json_schema", "schema": _strip_schema(PROPOSAL_SCHEMA)}}}
            if model.startswith(("claude-sonnet-5-5", "claude-opus-5", "claude-fable")):
                kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            resp = self.client.beta.messages.create(**kw)
            cost += (resp.usage.input_tokens * pin + resp.usage.output_tokens * pout) / 1e6
            if cost > cfg.agent.max_usd_per_call:
                raise ProposalError(f"LLM cost {cost:.4f} USD exceeds max_usd_per_call")
            if resp.stop_reason == "refusal":
                raise ProposalError("the model declined the request (stop_reason refusal)")
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            try:
                return parse_proposal(text), cost
            except ProposalError as e:
                last = e
                messages = messages + [{"role": "assistant", "content": text or "(empty)"},
                                       {"role": "user", "content": f"That reply was invalid ({e}). "
                                        "Reply again with only the JSON object."}]
        raise ProposalError(f"no valid proposal after {MAX_RETRIES} retries: {last}")


def get_agent(cfg, checks: dict, load_env: bool = True):
    if load_env:
        from dotenv import load_dotenv

        load_dotenv(Path(REPO) / ".env", override=False)
    if checks.get("agent_real_allowed") is True and os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicAgent()
    return MockAgent()
