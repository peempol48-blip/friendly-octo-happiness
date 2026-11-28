"""GPT through the OpenAI SDK (Responses API, strict JSON-schema output) for the agent demo.

Same contract as the Claude agent in llm.py: no tools, JSON only, validated, up to 2 retries; the
reviewer can only veto and fails closed (a refusal or unreadable review counts as a veto).
"""

from __future__ import annotations

import json

from src.agent.llm import MAX_OUTPUT_TOKENS, PROPOSAL_SCHEMA, SYSTEM, JSONProposalAgent, strict_schema
from src.agent.reviewer import REVIEW_SCHEMA, normalize_review
from src.agent.reviewer import SYSTEM as REVIEW_SYSTEM


def _format(name: str, schema: dict) -> dict:
    return {"format": {"type": "json_schema", "name": name, "schema": strict_schema(schema), "strict": True}}


def _read(resp) -> tuple[str, bool]:
    """-> (output text, refused). A refusal arrives as a content item of type 'refusal'."""
    for item in getattr(resp, "output", None) or []:
        if getattr(item, "type", "") == "message":
            for c in getattr(item, "content", None) or []:
                if getattr(c, "type", "") == "refusal":
                    return "", True
    text = getattr(resp, "output_text", "") or ""
    if getattr(resp, "status", "completed") == "incomplete":
        return "", False  # truncated (max_output_tokens): treated as an invalid reply and retried
    return text, False


class OpenAIAgent(JSONProposalAgent):
    name = "openai"
    provider = "openai"
    family = "GPT"

    def _default_client(self):
        from openai import OpenAI

        return OpenAI()

    def _ask(self, model, messages, system=SYSTEM, schema=PROPOSAL_SCHEMA, name="experiment_proposal"):
        resp = self.client.responses.create(
            model=model, instructions=system, input=messages,
            text=_format(name, schema), max_output_tokens=MAX_OUTPUT_TOKENS)
        text, refused = _read(resp)
        u = resp.usage
        return text, int(getattr(u, "input_tokens", 0) or 0), int(getattr(u, "output_tokens", 0) or 0), refused


class OpenAIReviewer:
    def __init__(self, model: str, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.name = model

    def review(self, memo: str, gates: dict) -> dict:
        resp = self.client.responses.create(
            model=self.name, instructions=REVIEW_SYSTEM,
            input=[{"role": "user", "content": json.dumps({"memo": memo, "gates": gates})}],
            text=_format("memo_review", REVIEW_SCHEMA), max_output_tokens=2000)
        text, refused = _read(resp)
        if refused:
            return {"veto": True, "reason": "overclaim", "note": "reviewer declined; treated as veto",
                    "reviewer": self.name}
        return normalize_review(text, self.name)
