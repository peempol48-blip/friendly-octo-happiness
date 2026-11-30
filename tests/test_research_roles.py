"""E7.3 research roles: near miss, family direction, critic (veto only), analyst (lessons), role inputs."""

import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from src.agent.llm import AnthropicAgent, ProposalError
from src.mining.miner import build_miner_input
from src.mining.pipeline import evaluate_expressions
from src.mining.store import load_candidates
from src.research.roles import (
    LLMAnalyst,
    LLMCritic,
    MockAnalyst,
    MockCritic,
    analyst_payload,
    clean_lesson,
    critic_payload,
    get_roles,
    near_miss,
    next_family,
)

FAIL2 = "train: IC Newey-West t >= 3.0; DSR >= 0.95"
FAIL1 = "DSR >= 0.95"


class _FakeMessages:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=self.texts.pop(0))],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=200))


def _agent(texts):
    fake = SimpleNamespace(beta=SimpleNamespace(messages=_FakeMessages(texts)))
    return AnthropicAgent(client=fake, model="claude-haiku-5-5"), fake.beta.messages


def _row(family, rnd, status="evaluated", g5=False, reasons=FAIL2, session="s1", expr="-ts_sum(ret, 5)"):
    return {"session_id": session, "round": rnd, "family": family, "status": status, "g5_pass": g5,
            "g5_reasons": reasons, "expr": expr, "ic_t": 1.0, "q5q1_t": 0.5, "coverage": 0.9, "reason": ""}


def _items(*exprs):
    return [{"expr": e, "hypothesis": "Short-term losers tend to bounce back over the next month.",
             "rationale": "Liquidity providers are paid for absorbing selling pressure."} for e in exprs]


def test_near_miss_counts_unmet_checks():
    assert near_miss(_row("reversal", 1, reasons=FAIL1)) is True
    assert near_miss(_row("reversal", 1, reasons=FAIL2)) is False
    assert near_miss(_row("reversal", 1, g5=True, reasons="")) is False
    assert near_miss(_row("reversal", 1, status="rejected", reasons="")) is False


def test_next_family_prefers_least_tried_then_config_order(fx_cfg):
    fams = fx_cfg.research.families
    assert next_family(pd.DataFrame(), fx_cfg) == fams[0] == "reversal"
    hist = pd.DataFrame([_row("reversal", 1)])
    assert next_family(hist, fx_cfg) == "trend"
    hist = pd.DataFrame([_row(f, k + 1) for k, f in enumerate(fams)] + [_row("reversal", 7)])
    assert next_family(hist, fx_cfg) == "trend"            # every family once, reversal twice
    assert next_family(pd.DataFrame([_row("no such family", 1)]), fx_cfg) == "reversal"    # unknown labels ignored


def test_family_without_near_miss_is_rested(fx_cfg):
    fams = fx_cfg.research.families
    rows = []
    for k, f in enumerate(fams):                           # two rounds each; only volatility has a near miss
        rows += [_row(f, 2 * k + 1), _row(f, 2 * k + 2, reasons=FAIL1 if f == "volatility" else FAIL2)]
    assert next_family(pd.DataFrame(rows), fx_cfg) == "volatility"
    rows = [r for r in rows if r["family"] != "volatility"] + [_row("volatility", 20), _row("volatility", 21)]
    assert next_family(pd.DataFrame(rows), fx_cfg) == "reversal"      # all rested: least tried, config order
    one = pd.DataFrame([_row("reversal", 1), _row("reversal", 2)] + [_row(f, 9) for f in fams[1:]])
    assert next_family(one, fx_cfg) == "trend"                        # reversal rested after two dry rounds


def test_mock_critic_vetoes_only_duplicates(fx_cfg):
    tried = {"-ts_sum(ret, 21)"}
    items = _items("-ts_sum(ret,21)", "-ts_mean(ret, 5)", "nope(ret)", "-ts_mean(ret,5)")
    verdicts, cost = MockCritic().review(items, tried, fx_cfg, max_usd=1.0)
    assert cost == 0.0 and [v["index"] for v in verdicts] == [0, 1, 2, 3]
    assert [v["veto"] for v in verdicts] == [True, False, False, True]     # tried; new; unparsable; repeat in batch
    assert "duplicate" in verdicts[0]["reason"] and verdicts[2]["reason"] == ""


def test_llm_critic_reads_vetoes_and_ignores_unknown_indexes(fx_cfg):
    reply = json.dumps({"reviews": [{"index": 1, "veto": True, "reason": "The formula measures volume, not reversal."},
                                    {"index": 9, "veto": True, "reason": "no such formula"}]})
    agent, fake = _agent([reply])
    verdicts, cost = LLMCritic(agent).review(_items("-ts_sum(ret, 21)", "volume / ts_mean(volume, 21)"), set(),
                                             fx_cfg, max_usd=1.0)
    assert [v["veto"] for v in verdicts] == [False, True] and "volume" in verdicts[1]["reason"] and cost > 0
    assert len(fake.calls) == 1


def test_unreadable_critic_reply_vetoes_nothing(fx_cfg):
    agent, _ = _agent(["not json", "still not json", "{}"])
    verdicts, cost = LLMCritic(agent).review(_items("-ts_sum(ret, 21)", "-ts_mean(ret, 5)"), set(), fx_cfg,
                                             max_usd=1.0)
    assert [v["veto"] for v in verdicts] == [False, False] and cost > 0


@pytest.mark.parametrize("text", ["In 2008 the reversal formulas did best.", "The 2016-03 rounds failed.",
                                  "AAPL-like large stocks dominate the top group.", "x" * 601, "   "])
def test_lesson_with_a_date_ticker_or_bad_length_is_refused(text):
    with pytest.raises(ProposalError):
        clean_lesson(text)


def test_clean_lesson_keeps_plain_text():
    t = "  Short windows of ret pass the IC check but fail the DSR; MOM and LV correlations stay low.  "
    assert clean_lesson(t) == t.strip()


def test_mock_analyst_sentence_is_deterministic_and_clean(fx_cfg):
    rows = [_row("reversal", 2, reasons=FAIL1), _row("reversal", 2), _row("reversal", 2, g5=True, reasons=""),
            _row("reversal", 2, status="rejected", reasons="")]
    a, cost = MockAnalyst().summarize(rows, "", fx_cfg, max_usd=1.0)
    assert cost == 0.0 and a == MockAnalyst().summarize(rows, "", fx_cfg, max_usd=1.0)[0]
    assert "reversal" in a and "4 formulas" in a and "1 passed" in a and "1 near miss" in a and "DSR" in a
    assert clean_lesson(a) == a


def test_llm_analyst_falls_back_to_the_mock_sentence_on_a_bad_lesson(fx_cfg):
    bad = json.dumps({"lesson": "In 2009 the bounce was strongest, so reversal works after crashes."})
    agent, _ = _agent([bad, bad, bad])
    rows = [_row("reversal", 1, reasons=FAIL1)]
    text, cost = LLMAnalyst(agent).summarize(rows, "", fx_cfg, max_usd=1.0)
    assert text == MockAnalyst().summarize(rows, "", fx_cfg, max_usd=1.0)[0] and cost > 0
    good = json.dumps({"lesson": "Reversal formulas with short windows came close; the DSR was the unmet check."})
    agent, _ = _agent([good])
    assert LLMAnalyst(agent).summarize(rows, "", fx_cfg, max_usd=1.0)[0].startswith("Reversal formulas")


def test_role_payloads_have_no_dates_tickers_or_later_periods(fx_built, fx_cfg):
    rows = [_row("reversal", 1, reasons=FAIL1), _row("trend", 2, g5=True, reasons="")]
    text = json.dumps(critic_payload(_items("-ts_sum(ret, 21)"), {"neg(ts_sum(ret,5))"}, fx_cfg)) \
        + json.dumps(analyst_payload(rows, "Earlier lesson.", fx_cfg))
    assert "-ts_sum(ret, 21)" in text and "Earlier lesson." in text and "reversal" in text
    assert not re.search(r"\d{4}-\d{2}", text) and not re.search(r"\b(19|20)\d{2}\b", text)
    ids = set(pd.read_parquet(fx_built.processed / "universe.parquet")["id"].astype(str))
    assert not ids & set(re.findall(r"[A-Za-z0-9_.-]+", text))
    assert "validation" not in text.lower() and "holdout" not in text.lower()


def test_family_survives_the_store_round_trip(fx_built, fx_cfg):
    evaluate_expressions(fx_cfg, fx_built, [{"expr": "-ts_sum(ret, 17)", "family": "reversal"},
                                            {"expr": "-ts_sum(ret, 19)"}], actor="human", log=lambda *_: None)
    c = load_candidates(fx_built, "fixture").set_index("expr")
    assert c.loc["-ts_sum(ret, 17)", "family"] == "reversal"
    assert pd.isna(c.loc["-ts_sum(ret, 19)", "family"]) or c.loc["-ts_sum(ret, 19)", "family"] == ""


def test_miner_input_carries_focus_lessons_and_near_misses(fx_cfg):
    hist = pd.DataFrame(columns=["expr", "status", "period"])
    plain = build_miner_input(hist, fx_cfg)
    assert not {"focus_family", "lessons", "near_misses"} & set(plain)          # E5 input is unchanged
    inp = build_miner_input(hist, fx_cfg, focus_family="trend", lessons="Short windows came close.",
                            near_misses=("-ts_sum(ret, 5)",))
    assert inp["focus_family"] == "trend" and inp["lessons"] == "Short windows came close."
    assert inp["near_misses"] == ["-ts_sum(ret, 5)"]


def test_get_roles_is_all_mock_without_permission(fx_cfg):
    r = get_roles(fx_cfg, {}, provider="anthropic", load_env=False)
    assert r.mock is True and "agent_real_allowed" in r.why
    assert isinstance(r.critic, MockCritic) and isinstance(r.analyst, MockAnalyst) and r.miner.mock is True
