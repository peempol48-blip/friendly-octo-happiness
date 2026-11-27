"""Memo reviewer (CLAUDE.md §12 step 5). It can only veto, for one of three reasons:
overclaim, cherry_pick, missing_caveat. It never passes a failed gate."""

from __future__ import annotations

import json
import re

REASONS = ("overclaim", "cherry_pick", "missing_caveat")
OVERCLAIM = re.compile(r"\b(prove[sd]?|proof|guarantee[sd]?|always|certainly|definitely|significant(ly)?)\b", re.I)
CAVEATS = ("holdout", "delisted", "prior knowledge")

REVIEW_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["veto", "reason", "note"],
    "properties": {"veto": {"type": "boolean"},
                   "reason": {"type": ["string", "null"], "enum": [*REASONS, None]},
                   "note": {"type": "string"}},
}
SYSTEM = ("You review a short research memo about one backtest experiment. You may only veto, and only for one "
          "reason: 'overclaim' (claims beyond what the numbers and gate show), 'cherry_pick' (reports a favourable "
          "slice and hides the rest), or 'missing_caveat' (omits that the holdout is unopened, that delisted stocks "
          "are missing, or that the proposer may have prior knowledge). You cannot pass a failed gate. Reply with "
          "JSON: veto (bool), reason (one of the three, or null), note (one sentence).")


class MockReviewer:
    name = "mock"

    def review(self, memo: str, gates: dict) -> dict:
        if OVERCLAIM.search(memo):
            return {"veto": True, "reason": "overclaim", "note": "absolute language", "reviewer": self.name}
        if "## Caveats" not in memo or not all(c in memo.lower() for c in CAVEATS):
            return {"veto": True, "reason": "missing_caveat", "note": "caveats section incomplete",
                    "reviewer": self.name}
        if not ("first half" in memo and "second half" in memo):
            return {"veto": True, "reason": "cherry_pick", "note": "both validation halves must be shown",
                    "reviewer": self.name}
        return {"veto": False, "reason": None, "note": "no veto", "reviewer": self.name}


class AnthropicReviewer:
    def __init__(self, model: str, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.name = model

    def review(self, memo: str, gates: dict) -> dict:
        resp = self.client.beta.messages.create(
            model=self.name, max_tokens=2000, system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps({"memo": memo, "gates": gates})}],
            output_config={"format": {"type": "json_schema", "schema": REVIEW_SCHEMA}})
        if resp.stop_reason == "refusal":
            return {"veto": True, "reason": "overclaim", "note": "reviewer declined; treated as veto",
                    "reviewer": self.name}
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return normalize_review(text, self.name)


def normalize_review(text: str, reviewer: str) -> dict:
    """Parse a reviewer reply. Unreadable = veto (fails closed); a veto needs one of the three reasons."""
    try:
        out = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"veto": True, "reason": "overclaim", "note": "unreadable review; treated as veto", "reviewer": reviewer}
    if not isinstance(out, dict):
        return {"veto": True, "reason": "overclaim", "note": "unreadable review; treated as veto", "reviewer": reviewer}
    reason = out.get("reason") if out.get("reason") in REASONS else None
    veto = bool(out.get("veto")) and reason is not None
    return {"veto": veto, "reason": reason if veto else None, "note": str(out.get("note", ""))[:300],
            "reviewer": reviewer}
