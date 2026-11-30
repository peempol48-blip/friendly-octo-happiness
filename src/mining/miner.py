"""E5 AI miner (design §5.5): Claude, GPT or a mock proposes formulas; Factor Lab computes and judges them.

What the miner sees: the formula language, the two base factors, the acceptance rule, and the formulas
already tried on this snapshot with their train-period aggregates (IC, t, coverage, correlations, why
they failed). It never sees dates, tickers, prices, or any result from a later period.

A session runs up to `rounds` rounds of up to `per_round` formulas and stops early at `max_candidates`
or when the LLM spend reaches `max_usd_per_session`. A round whose reply never validates is ledgered
(experiment_type mined_factor_llm_error) and the session goes on.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jsonschema
import pandas as pd

from src.agent.llm import ProposalError, resolve_provider
from src.config import config_hash
from src.ledger import append_rows
from src.manifest import git_info, utc_now
from src.mining.pipeline import evaluate_expressions, prepare
from src.mining.store import load_candidates, new_session, read_session, update_session
from src.paths import REPO

FACTOR_SCHEMA = json.loads((REPO / "schemas" / "factor_proposal.schema.json").read_text(encoding="utf-8"))
LLM_ERROR = "mined_factor_llm_error"
HISTORY_MAX = 80

MINER_SYSTEM = (
    "You are a quantitative equity researcher. Propose new stock-ranking formulas written in the small formula "
    "language described in the user message. A formula is computed for every S&P 500 member at each month end "
    "from daily data up to that day only; stocks with higher values are expected to earn higher returns over "
    "the next month. You see aggregated results of formulas already tried (no tickers, no dates). Propose "
    "economically motivated formulas that differ from the tried ones and from the two base factors "
    "(rescaling, ranking or z-scoring a formula does not change its ranks), and respect the limits. Every "
    "extra formula raises the acceptance bar, so prefer a few well-reasoned ideas over many variations. "
    "Reply with one JSON object {\"factors\": [...]} with at most the requested number of items; each item has "
    "hypothesis, expression and rationale, in plain words, without quoting numbers from the results."
)

FIELD_HELP = {
    "adj_close": "daily close adjusted for splits and dividends",
    "adj_open": "daily open on the same adjustment",
    "adj_high": "daily high on the same adjustment",
    "adj_low": "daily low on the same adjustment",
    "volume": "daily shares traded",
    "ret": "daily return computed from adj_close",
}
OPERATOR_HELP = {
    "x + y, x - y, x * y, x / y": "arithmetic; division by zero gives a missing value",
    "-x": "negation",
    "abs(x), log(x), sign(x)": "element-wise; log of a non-positive value is missing",
    "delay(x, n)": "value n trading days earlier (n >= 1)",
    "delta(x, n)": "x - delay(x, n)",
    "ts_mean(x, n), ts_std(x, n), ts_min(x, n), ts_max(x, n), ts_sum(x, n)":
        "over the last n trading days including today (n >= 2)",
    "ts_rank(x, n)": "percentile of today's value within the last n days",
    "ts_zscore(x, n)": "(x - ts_mean(x, n)) / ts_std(x, n)",
    "ts_corr(x, y, n)": "rolling correlation of x and y over the last n days",
    "rank(x)": "cross-sectional percentile across the members today",
    "zscore(x)": "cross-sectional z-score across the members today",
    "winsor(x, p)": "clip at the p and 1-p cross-sectional quantiles (0 < p < 0.5)",
}
BASE_FACTORS = [
    {"name": "Momentum", "formula": "delay(adj_close, 21) / delay(adj_close, 252) - 1",
     "note": "twelve-month return skipping the last month; already in the lab"},
    {"name": "Low Vol", "formula": "-ts_std(ret, 63)",
     "note": "minus the volatility of daily returns over three months; already in the lab"},
]


def parse_factors(text: str, cfg) -> dict:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        raise ProposalError(f"not JSON: {e}") from e
    try:
        jsonschema.validate(obj, FACTOR_SCHEMA)
    except jsonschema.ValidationError as e:
        raise ProposalError(f"schema: {e.message}") from e
    k = cfg.mining.per_round
    if len(obj["factors"]) > k:
        raise ProposalError(f"too many formulas: {len(obj['factors'])} > {k}")
    return obj


class MockMiner:
    provider = "mock"
    mock = True
    label = "MOCK MINER (config mining.mock_expressions)"

    def __init__(self, why: str = "provider is mock"):
        self.why = why

    def propose_factors(self, inp: dict, cfg, max_usd: float, tried=frozenset()) -> tuple[list[dict], float]:
        todo = [e for e in cfg.mining.mock_expressions if e not in tried][: inp["n_formulas"]]
        return [{"expression": e, "hypothesis": "Fixed formula from the config (mock miner, no LLM).",
                 "rationale": "Used to test and demonstrate the mining loop without an API key."} for e in todo], 0.0


class LLMMiner:
    mock = False
    why = ""

    def __init__(self, agent):
        self.agent = agent
        self.provider = agent.provider

    @property
    def label(self) -> str:
        return self.agent.label

    def propose_factors(self, inp: dict, cfg, max_usd: float, tried=frozenset()) -> tuple[list[dict], float]:
        obj, cost = self.agent.ask_json(cfg, inp, FACTOR_SCHEMA, MINER_SYSTEM, lambda t: parse_factors(t, cfg),
                                        "factor_proposal", max_usd)
        return obj["factors"], cost


def get_miner(cfg, checks: dict, provider: str | None = None, load_env: bool = True):
    if load_env:
        from dotenv import load_dotenv

        load_dotenv(Path(REPO) / ".env", override=False)
    p, why = resolve_provider(cfg, checks, provider)
    if p == "mock":
        return MockMiner(why=why)
    if p == "anthropic":
        from src.agent.llm import AnthropicAgent

        return LLMMiner(AnthropicAgent(model=cfg.agent.model))
    from src.agent.openai_llm import OpenAIAgent

    return LLMMiner(OpenAIAgent(model=cfg.agent.openai_model))


def _r(x, nd: int = 3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def build_miner_input(hist: pd.DataFrame, cfg, focus_family: str | None = None, lessons: str = "",
                      near_misses=()) -> dict:
    """The miner's whole view: language, limits, base factors, acceptance rule, train aggregates of tried formulas."""
    m, g = cfg.mining, cfg.gates
    tried = []
    hist = hist[hist["period"] == "train"] if "period" in hist.columns else hist
    for r in hist.tail(HISTORY_MAX).to_dict("records"):
        t = {"expression": str(r["expr"]), "status": r["status"]}
        if r["status"] == "evaluated":
            t.update({k: _r(r[c]) for k, c in (
                ("ic_mean", "ic_mean"), ("ic_t", "ic_t"), ("q5_q1_mean", "q5q1_mean"), ("q5_q1_t", "q5q1_t"),
                ("active_sharpe_monthly", "active_sharpe_m"), ("coverage", "coverage"),
                ("corr_with_momentum", "corr_mom"), ("corr_with_low_vol", "corr_lv"), ("turnover", "turnover"))})
            t["passed_g5"] = bool(r["g5_pass"])
            t["not_met"] = r["g5_reasons"] if isinstance(r["g5_reasons"], str) else ""
        else:
            t["passed_g5"] = False
            t["reason"] = r["reason"] if r["status"] == "rejected" and isinstance(r["reason"], str) else "evaluation error"
        tried.append(t)
    return {
        "task": f"Propose up to {m.per_round} new formulas that rank stocks by expected next-month return.",
        "n_formulas": m.per_round,
        "language": {
            "fields": FIELD_HELP, "operators": OPERATOR_HELP,
            "limits": {"max_length_chars": m.max_len, "max_depth": m.max_depth, "max_window_days": m.max_window,
                       "max_constants_besides_windows": m.max_consts},
            "rules": ["windows are whole-number constants", "nothing can look at future days",
                      "a formula must use at least one field",
                      "the formula's value must be unitless: price fields and volume are levels (they are "
                      "adjusted for later splits and dividends) and may appear only inside a ratio within the "
                      "same stock, e.g. adj_close / ts_mean(adj_close, 50) or volume / ts_mean(volume, 63)",
                      "rank, zscore, winsor and log accept only unitless input; ts_rank, ts_zscore, ts_corr and "
                      "sign are unitless for any input; ret is unitless"],
        },
        "base_factors": BASE_FACTORS,
        "acceptance": {"rule": "G5", "ic_t_min": g.t_new, "q5_q1_t_min": g.t_new, "max_abs_corr": m.max_corr,
                       "min_coverage": m.min_coverage, "dsr_min": g.dsr_min,
                       "note": "the deflated Sharpe counts every formula tried, so each extra try raises the bar"},
        "tried": tried,
        **({"focus_family": focus_family,
            "focus_note": "explore this idea family in this round; the families are " + ", ".join(cfg.research.families)}
           if focus_family else {}),
        **({"lessons": lessons} if lessons else {}),
        **({"near_misses": list(near_misses),
            "near_miss_note": "these failed exactly one check and may be worth one refinement"} if near_misses else {}),
    }


def _ledger_llm_error(cfg, paths, sid: str, rnd: int, miner, cost: float, msg: str) -> None:
    commit, _ = git_info(paths.repo)
    append_rows(paths.ledger, [{
        "run_id": f"{sid}_r{rnd:02d}", "created_utc": utc_now(), "git_commit": commit,
        "config_hash": config_hash(cfg), "snapshot_id": cfg.data.snapshot_id, "period": "train", "actor": "agent",
        "experiment_type": LLM_ERROR, "params_json": json.dumps({"round": rnd, "source": miner.label}, sort_keys=True),
        "parent_run_id": "", "method": "", "status": "rejected", "llm_cost_usd": cost,
        "notes": f"no valid formula list: {msg}",
    }])


def run_mining(cfg, paths, checks: dict, provider: str | None = None, rounds: int | None = None, log=print,
               miner=None, load_env: bool = True) -> Path:
    m = cfg.mining
    miner = miner or get_miner(cfg, checks, provider, load_env)
    snap = cfg.data.snapshot_id
    ctx = prepare(cfg, paths, log)
    d = new_session(paths, "mine", {"snapshot_id": snap, "config_hash": config_hash(cfg), "period": "train",
                                    "actor": "agent", "provider": miner.provider, "source": miner.label,
                                    "mock": miner.mock, "why_mock": miner.why if miner.mock else ""})
    spent, n, done, stopped = 0.0, 0, 0, "rounds done"
    for rnd in range(1, (rounds or m.rounds) + 1):
        if n >= m.max_candidates:
            stopped = f"max_candidates ({m.max_candidates}) reached"
            break
        left = m.max_usd_per_session - spent
        if left <= 0:
            stopped = f"budget reached ({spent:.4f} of {m.max_usd_per_session:.2f} USD)"
            break
        hist = load_candidates(paths, snap)
        inp = build_miner_input(hist, cfg)
        done = rnd
        log(f"round {rnd}: asking {miner.label} for up to {m.per_round} formulas ...")
        try:
            factors, cost = miner.propose_factors(inp, cfg, min(cfg.agent.max_usd_per_call, left),
                                                  tried=frozenset(hist["expr"].astype(str)))
        except ProposalError as e:
            spent += e.cost
            _ledger_llm_error(cfg, paths, d.name, rnd, miner, e.cost, str(e))
            log(f"round {rnd}: no valid formula list ({e}); ledgered, continuing")
            continue
        spent += cost
        if not factors:
            stopped = "mock miner has no untried formulas left" if miner.mock else "the model proposed no formula"
            break
        factors = factors[: m.max_candidates - n]
        items = [{"expr": f["expression"], "hypothesis": f.get("hypothesis", ""), "rationale": f.get("rationale", ""),
                  "source": miner.label, "round": rnd, "llm_cost_usd": cost / len(factors)} for f in factors]
        evaluate_expressions(cfg, paths, items, actor="agent", log=log, session_dir=d, ctx=ctx)
        n += len(items)
    else:
        if spent >= m.max_usd_per_session:
            stopped = f"budget reached ({spent:.4f} of {m.max_usd_per_session:.2f} USD)"
    rows, _ = read_session(d)
    update_session(d, rounds_done=done, spent_usd=round(spent, 6), stopped=stopped, n_candidates=len(rows),
                   n_passed=int(sum(bool(r.get("g5_pass")) for r in rows)), updated_utc=utc_now())
    return d
