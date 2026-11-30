"""E7.3 research roles (prereg Addendum E7.3): critic, analyst and the fixed direction rule.

The proposer is the E5 miner. The critic may only veto, before evaluation: a vetoed formula never touches
data, so it is traced but is not a ledger trial. The analyst writes one short lesson per round from that
round's train aggregates. Every role sees train aggregates only: no dates, tickers, prices, validation or
holdout values. Each role has a mock, so the loop runs with no API key.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import jsonschema
import pandas as pd

from src.agent.llm import ProposalError, resolve_provider
from src.mining.dsl import DSLError, canonical, parse
from src.paths import REPO

CRITIC_SCHEMA = json.loads((REPO / "schemas" / "critic_review.schema.json").read_text(encoding="utf-8"))
LESSON_SCHEMA = json.loads((REPO / "schemas" / "lesson.schema.json").read_text(encoding="utf-8"))
LESSON_MAX = 600
TRIED_MAX = 80
ALLOWED_CAPS = {"IC", "ICIR", "DSR", "EW", "NW", "MOM", "LV", "OK", "AI"}

CRITIC_SYSTEM = (
    "You review stock-ranking formulas before they are tested. For each formula decide only whether to veto "
    "it. Veto when the formula does not measure what its hypothesis says, or when it is a rescaled, re-ranked "
    "or otherwise equivalent copy of a formula already tried. Do not judge whether the idea will make money; "
    "the test decides that. Reply with one JSON object {\"reviews\": [{\"index\", \"veto\", \"reason\"}]} with "
    "one item per formula, in plain words, without quoting numbers."
)
ANALYST_SYSTEM = (
    "You summarise one round of a factor search. You see aggregated train-period results of the formulas tried "
    "in this round (no tickers, no dates) and the lessons written so far. Write one short lesson (at most three "
    "sentences) that would help choose better formulas next: what kind of formula came close, which check was "
    "not met, what to avoid. Do not mention dates, years, stock names or tickers. Reply with one JSON object "
    "{\"lesson\": \"...\"}."
)


# ----------------------------------------------------------------------------- direction rule
def _s(x) -> str:
    return "" if x is None or (isinstance(x, float) and x != x) else str(x)


def near_miss(row: dict) -> bool:
    """Evaluated, not a G5 pass, and exactly one G5 check unmet."""
    if _s(row.get("status")) != "evaluated" or bool(row.get("g5_pass")) is True:
        return False
    reasons = [r for r in _s(row.get("g5_reasons")).split("; ") if r.strip()]
    return len(reasons) == 1


def next_family(hist: pd.DataFrame, cfg) -> str:
    """Fixed rule: a family whose last `family_rest_after` rounds produced no G5 pass and no near miss is
    rested; among the others the least-tried family (in rounds) is next, ties in config order. If every
    family is rested, the least-tried overall."""
    fams = list(cfg.research.families)
    rest_after = int(cfg.research.family_rest_after)
    rounds: dict[str, list[bool]] = {f: [] for f in fams}          # per family, per round: any pass or near miss
    if hist is not None and len(hist) and "family" in hist.columns:
        h = hist[hist["family"].map(_s).isin(fams)]
        for (_sid, _rnd, fam), g in h.groupby(["session_id", "round", "family"], sort=False, dropna=False):
            recs = g.to_dict("records")
            rounds[_s(fam)].append(any(bool(r.get("g5_pass")) is True or near_miss(r) for r in recs))
    rested = {f for f, r in rounds.items() if len(r) >= rest_after and not any(r[-rest_after:])}
    pool = [f for f in fams if f not in rested] or fams
    return min(pool, key=lambda f: (len(rounds[f]), fams.index(f)))


# ----------------------------------------------------------------------------- payloads (what a role sees)
def _r(x, nd: int = 3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if v == v and abs(v) != float("inf") else None


def critic_payload(items: list[dict], tried, cfg) -> dict:
    return {
        "task": "Review each formula. Veto only for a hypothesis/formula mismatch or a copy of a tried formula.",
        "formulas": [{"index": k, "hypothesis": _s(it.get("hypothesis")), "expression": _s(it.get("expr")),
                      "rationale": _s(it.get("rationale"))} for k, it in enumerate(items)],
        "already_tried_canonical_forms": sorted(tried)[:TRIED_MAX],
        "note": "rank, zscore, a positive rescaling or adding a constant do not change a formula's ranking",
    }


def analyst_payload(round_rows: list[dict], lessons: str, cfg) -> dict:
    out = []
    for r in round_rows:
        t = {"expression": _s(r.get("expr")), "family": _s(r.get("family")), "status": _s(r.get("status"))}
        if t["status"] == "evaluated":
            t.update({"ic_t": _r(r.get("ic_t")), "q5_q1_t": _r(r.get("q5q1_t")), "coverage": _r(r.get("coverage")),
                      "passed_g5": bool(r.get("g5_pass")) is True, "not_met": _s(r.get("g5_reasons")),
                      "near_miss": near_miss(r)})
        else:
            t["reason"] = _s(r.get("reason"))
        out.append(t)
    return {"task": "Write one short lesson from this round.", "round_results": out, "lessons_so_far": _s(lessons)}


def clean_lesson(text: str) -> str:
    """A lesson may not carry dates, years or ticker-like tokens, and is at most LESSON_MAX characters."""
    t = _s(text).strip()
    if not t:
        raise ProposalError("empty lesson")
    if len(t) > LESSON_MAX:
        raise ProposalError(f"lesson longer than {LESSON_MAX} characters")
    if re.search(r"\d{4}-\d{2}", t) or re.search(r"\b(19|20)\d{2}\b", t):
        raise ProposalError("lesson mentions a date or a year")
    caps = set(re.findall(r"\b[A-Z]{2,5}\b", t)) - ALLOWED_CAPS
    if caps:
        raise ProposalError(f"lesson contains ticker-like tokens: {sorted(caps)}")
    return t


# ----------------------------------------------------------------------------- critic
def _canon(expr: str) -> str | None:
    try:
        return canonical(parse(_s(expr)))
    except DSLError:
        return None


def _no_veto(items) -> list[dict]:
    return [{"index": k, "veto": False, "reason": ""} for k in range(len(items))]


class MockCritic:
    provider = "mock"
    mock = True
    label = "MOCK CRITIC (rule: duplicate of a formula already tried)"

    def review(self, items: list[dict], tried, cfg, max_usd: float) -> tuple[list[dict], float]:
        seen = {_canon(x) or _s(x) for x in tried}     # raw formulas or canonical forms
        out = _no_veto(items)
        for k, it in enumerate(items):
            c = _canon(it.get("expr"))
            if c is None:
                continue                     # unparsable: not the critic's call; the evaluator rejects and ledgers it
            if c in seen:
                out[k] = {"index": k, "veto": True, "reason": "duplicate of a formula already tried"}
            seen.add(c)
        return out, 0.0


def _parse_reviews(text: str) -> dict:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        raise ProposalError(f"not JSON: {e}") from e
    try:
        jsonschema.validate(obj, CRITIC_SCHEMA)
    except jsonschema.ValidationError as e:
        raise ProposalError(f"schema: {e.message}") from e
    return obj


class LLMCritic:
    mock = False

    def __init__(self, agent):
        self.agent = agent
        self.provider = agent.provider

    @property
    def label(self) -> str:
        return self.agent.label

    def review(self, items: list[dict], tried, cfg, max_usd: float) -> tuple[list[dict], float]:
        out = _no_veto(items)
        try:
            obj, cost = self.agent.ask_json(cfg, critic_payload(items, tried, cfg), CRITIC_SCHEMA, CRITIC_SYSTEM,
                                            _parse_reviews, "critic_review", max_usd)
        except ProposalError as e:
            return out, float(e.cost)        # an unreadable critic reply vetoes nothing (prereg E7.3)
        for r in obj["reviews"]:
            k = int(r["index"])
            if 0 <= k < len(items) and r["veto"] is True:
                out[k] = {"index": k, "veto": True, "reason": _s(r.get("reason"))[:300]}
        return out, float(cost)


# ----------------------------------------------------------------------------- analyst
class MockAnalyst:
    provider = "mock"
    mock = True
    label = "MOCK ANALYST (counts from the round's results)"

    def summarize(self, round_rows: list[dict], lessons: str, cfg, max_usd: float) -> tuple[str, float]:
        n = len(round_rows)
        fam = Counter(_s(r.get("family")) or "other" for r in round_rows).most_common(1)[0][0] if n else "other"
        passed = sum(bool(r.get("g5_pass")) is True for r in round_rows)
        near = sum(near_miss(r) for r in round_rows)
        unmet = Counter(x for r in round_rows if _s(r.get("status")) == "evaluated"
                        for x in _s(r.get("g5_reasons")).split("; ") if x.strip())
        text = (f"Family {fam}: {n} formulas tried, {passed} passed G5, {near} near miss"
                f"{'' if near == 1 else 'es'}.")
        if unmet:
            text += f" Most common unmet check: {unmet.most_common(1)[0][0]}."
        return text, 0.0


def _parse_lesson(text: str) -> dict:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        raise ProposalError(f"not JSON: {e}") from e
    try:
        jsonschema.validate(obj, LESSON_SCHEMA)
    except jsonschema.ValidationError as e:
        raise ProposalError(f"schema: {e.message}") from e
    obj["lesson"] = clean_lesson(obj["lesson"])
    return obj


class LLMAnalyst:
    mock = False

    def __init__(self, agent):
        self.agent = agent
        self.provider = agent.provider

    @property
    def label(self) -> str:
        return self.agent.label

    def summarize(self, round_rows: list[dict], lessons: str, cfg, max_usd: float) -> tuple[str, float]:
        try:
            obj, cost = self.agent.ask_json(cfg, analyst_payload(round_rows, lessons, cfg), LESSON_SCHEMA,
                                            ANALYST_SYSTEM, _parse_lesson, "lesson", max_usd)
        except ProposalError as e:           # no usable lesson: fall back to the counted sentence
            return MockAnalyst().summarize(round_rows, lessons, cfg, max_usd)[0], float(e.cost)
        return obj["lesson"], float(cost)


# ----------------------------------------------------------------------------- wiring
@dataclass
class Roles:
    miner: object
    critic: object
    analyst: object
    mock: bool
    why: str
    provider: str = "mock"


def get_roles(cfg, checks: dict, provider: str | None = None, load_env: bool = True) -> Roles:
    """Proposer, critic and analyst from one provider; all mock when a real call is not allowed or has no key."""
    from src.mining.miner import MockMiner, get_miner

    if load_env:
        from dotenv import load_dotenv

        load_dotenv(Path(REPO) / ".env", override=False)
    p, why = resolve_provider(cfg, checks, provider)
    if p == "mock":
        return Roles(MockMiner(why=why), MockCritic(), MockAnalyst(), True, why, "mock")
    miner = get_miner(cfg, checks, provider, load_env=False)
    if p == "anthropic":
        from src.agent.llm import AnthropicAgent

        mk = lambda: AnthropicAgent(model=cfg.agent.reviewer_model)        # noqa: E731
    else:
        from src.agent.openai_llm import OpenAIAgent

        mk = lambda: OpenAIAgent(model=cfg.agent.openai_reviewer_model)    # noqa: E731
    return Roles(miner, LLMCritic(mk()), LLMAnalyst(mk()), False, "", p)
