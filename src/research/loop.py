"""E7.3 research loop (prereg Addendum E7.3): a fixed sequence of steps that can be resumed.

    data_check -> baseline -> mine (rounds: propose, critique, evaluate, learn) -> placebo -> confirm ->
    walkforward -> report

Code decides every verdict; the LLM roles only propose, veto and summarise. The state of a session lives in
runs/research/<session>/state.json. A step that is `done` or `skipped` is never run again, so resuming a
session adds no ledger trial for finished work. A step that raises is marked `failed` and the session can be
resumed. Mining keeps its formulas in the ordinary mining store (one session), so every existing rule about
trials, duplicates and the DSR applies unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import config_hash
from src.manifest import utc_now, write_json
from src.runs import data_fingerprint

STEPS = ("data_check", "baseline", "mine", "placebo", "confirm", "walkforward", "report")
FINISHED = ("done", "skipped")
NEAR_MISS_MAX = 5


class ResearchError(Exception):
    pass


def research_dir(paths) -> Path:
    return paths.runs / "research"


def load_state(session_dir) -> dict:
    return json.loads((Path(session_dir) / "state.json").read_text(encoding="utf-8"))


def _save(session_dir: Path, state: dict) -> None:
    write_json(Path(session_dir) / "state.json", state)


def _trace(session_dir: Path, **event) -> None:
    with (Path(session_dir) / "trace.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"at": utc_now(), **event}, ensure_ascii=False, sort_keys=True) + "\n")


def _unfinished(state: dict) -> bool:
    return any(state["steps"].get(s, {}).get("status") not in FINISHED for s in STEPS)


def sessions(paths) -> list[Path]:
    d = research_dir(paths)
    return sorted(p for p in d.iterdir() if (p / "state.json").exists()) if d.exists() else []


def latest_unfinished(paths) -> Path | None:
    for d in reversed(sessions(paths)):
        if _unfinished(load_state(d)):
            return d
    return None


def latest_session(paths) -> Path | None:
    s = sessions(paths)
    return s[-1] if s else None


def _new_session(cfg, paths, roles) -> tuple[Path, dict]:
    base = f"{utc_now().replace('-', '').replace(':', '').replace('Z', '')}_research"
    sid, k = base, 1
    while (research_dir(paths) / sid).exists():
        k += 1
        sid = f"{base}_{k}"
    d = research_dir(paths) / sid
    d.mkdir(parents=True)
    state = {"session_id": sid, "created_utc": utc_now(), "config_hash": config_hash(cfg),
             "snapshot_id": cfg.data.snapshot_id, "data_hash": data_fingerprint(paths), "provider": roles.provider, "mock": bool(roles.mock),
             "why_mock": roles.why if roles.mock else "", "proposer": roles.miner.label,
             "critic": roles.critic.label, "analyst": roles.analyst.label,
             "mining_session": None, "rounds_done": 0, "spent_usd": 0.0, "n_vetoed": 0, "vetoed": [], "steps": {}}
    _save(d, state)
    return d, state


# ----------------------------------------------------------------------------- steps
def _data_check(cfg, paths, d, state, roles, rounds, log, cache) -> dict:
    from src.data.survivorship import build_survivorship
    from src.engine import EngineError

    if not (paths.processed / "panel_dev.parquet").exists():
        raise EngineError(f"no processed panel at {paths.processed}; run `build` first")
    surv = build_survivorship(cfg, paths)
    return {"exit_coverage": surv["exit_coverage"], "survivor_only": surv["survivor_only"],
            "terminated": surv["terminated"], "priced_names": surv["priced_names"]}


def _baseline(cfg, paths, d, state, roles, rounds, log, cache) -> dict:
    from src.data.survivorship import build_survivorship
    from src.engine import run_backtest
    from src.runs import reusable_pair, write_gates_report

    pair = reusable_pair(paths, cfg)
    reused = pair is not None
    if pair is None:
        run_backtest(cfg, paths, "train", actor="system", notes="research loop baseline", log=log)
        run_backtest(cfg, paths, "validation", actor="system", notes="research loop baseline", log=log)
        pair = reusable_pair(paths, cfg)
        if pair is None:
            raise ResearchError("the baseline backtests did not produce a valid run pair (G0 failed?)")
    tr, va = pair
    write_gates_report(cfg, paths, tr, va)
    build_survivorship(cfg, paths)          # now with the pair's benchmark gap and haircut sensitivity
    return {"train_run_id": tr["run_id"], "validation_run_id": va["run_id"], "reused": reused}


def _ctx(cfg, paths, log, cache):
    if "ctx" not in cache:
        from src.mining.pipeline import prepare

        cache["ctx"] = prepare(cfg, paths, log)
    return cache["ctx"]


def _cap(cfg, spent: float) -> float:
    """USD one more LLM call may spend: the per-call cap, or what is left of the session budget."""
    return max(min(cfg.agent.max_usd_per_call, cfg.mining.max_usd_per_session - spent), 0.0)


def _mine(cfg, paths, d, state, roles, rounds, log, cache) -> dict:
    from src.agent.llm import ProposalError
    from src.mining.miner import _ledger_llm_error, build_miner_input
    from src.mining.pipeline import evaluate_expressions
    from src.mining.store import load_candidates, mining_dir, new_session, read_session, update_session
    from src.research.roles import near_miss, next_family

    m, snap = cfg.mining, cfg.data.snapshot_id
    total = int(rounds or cfg.research.rounds)
    ctx = _ctx(cfg, paths, log, cache)
    if state.get("mining_session"):
        sdir = mining_dir(paths) / state["mining_session"]
    else:
        sdir = new_session(paths, "research", {"snapshot_id": snap, "config_hash": config_hash(cfg),
                                               "period": "train", "actor": "agent", "provider": roles.provider,
                                               "source": roles.miner.label, "mock": bool(roles.mock),
                                               "why_mock": roles.why if roles.mock else "",
                                               "research_session": state["session_id"]})
        state["mining_session"] = sdir.name
        _save(d, state)
    lessons_p = d / "lessons.md"
    spent, stopped = float(state.get("spent_usd", 0.0)), "rounds done"
    for rnd in range(int(state.get("rounds_done", 0)) + 1, total + 1):
        n = len(read_session(sdir)[0])
        if n >= m.max_candidates:
            stopped = f"max_candidates ({m.max_candidates}) reached"
            break
        left = m.max_usd_per_session - spent
        if left <= 0:
            stopped = f"budget reached ({spent:.4f} of {m.max_usd_per_session:.2f} USD)"
            break
        hist = load_candidates(paths, snap)
        fam = next_family(hist, cfg)
        lessons = lessons_p.read_text(encoding="utf-8") if lessons_p.exists() else ""
        near = [str(r["expr"]) for r in hist.to_dict("records") if near_miss(r)][-NEAR_MISS_MAX:]
        inp = build_miner_input(hist, cfg, focus_family=fam, lessons=lessons, near_misses=near)
        vetoed = list(state.get("vetoed", []))
        if vetoed:                               # a vetoed formula was never tested; do not ask for it again
            inp["vetoed_by_critic"] = vetoed[-NEAR_MISS_MAX * 4:]
        log(f"round {rnd} ({fam}): asking {roles.miner.label} for up to {m.per_round} formulas ...")
        try:
            tried = frozenset(hist["expr"].astype(str)) | frozenset(v["expression"] for v in vetoed)
            factors, cost = roles.miner.propose_factors(inp, cfg, _cap(cfg, spent), tried=tried)
        except ProposalError as e:
            spent += e.cost
            _ledger_llm_error(cfg, paths, sdir.name, rnd, roles.miner, e.cost, str(e))
            _trace(d, round=rnd, role="proposer", family=fam, verdict="no valid reply", reason=str(e))
            state.update(rounds_done=rnd, spent_usd=round(spent, 6))
            _save(d, state)
            continue
        spent += cost
        if not factors:
            stopped = "the proposer has no untried formula left" if roles.miner.mock else "the model proposed no formula"
            _trace(d, round=rnd, role="proposer", family=fam, verdict="nothing proposed", reason=stopped)
            state.update(rounds_done=rnd, spent_usd=round(spent, 6))
            _save(d, state)
            break
        factors = factors[: m.max_candidates - n]
        items = [{"expr": f["expression"], "hypothesis": f.get("hypothesis", ""), "rationale": f.get("rationale", ""),
                  "source": roles.miner.label, "round": rnd, "family": fam, "llm_cost_usd": cost / len(factors)}
                 for f in factors]
        known = set(hist["canonical"].dropna().astype(str)) if "canonical" in hist.columns else set()
        verdicts, c_cost = roles.critic.review(items, known, cfg, _cap(cfg, spent))
        spent += c_cost
        keep = []
        for it, v in zip(items, verdicts, strict=True):
            if v["veto"]:
                state["n_vetoed"] = int(state.get("n_vetoed", 0)) + 1
                state.setdefault("vetoed", []).append({"expression": it["expr"], "reason": v["reason"]})
                _trace(d, round=rnd, role="critic", family=fam, formula=it["expr"], hypothesis=it["hypothesis"],
                       verdict="vetoed", reason=v["reason"])
            else:
                keep.append(it)
        _save(d, state)
        round_rows = []
        if keep:
            df = evaluate_expressions(cfg, paths, keep, actor="agent", log=log, session_dir=sdir, ctx=ctx)
            round_rows = df.to_dict("records")
            for r in round_rows:
                ok = r["status"] == "evaluated"
                _trace(d, round=rnd, role="evaluator", family=fam, formula=r["expr"], hypothesis=r.get("hypothesis", ""),
                       verdict=("G5 PASS" if r["g5_pass"] else "G5 FAIL") if ok else r["status"],
                       reason=(r["g5_reasons"] if ok else r["reason"]) or "")
        lesson, a_cost = roles.analyst.summarize(round_rows, lessons, cfg, _cap(cfg, spent))
        spent += a_cost
        with lessons_p.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"- Round {rnd} ({fam}): {lesson}\n")
        _trace(d, round=rnd, role="analyst", family=fam, verdict="lesson", reason=lesson)
        state.update(rounds_done=rnd, spent_usd=round(spent, 6))
        _save(d, state)
    rows, _ = read_session(sdir)
    n_passed = int(sum(bool(r.get("g5_pass")) for r in rows))
    update_session(sdir, rounds_done=state["rounds_done"], spent_usd=round(spent, 6), stopped=stopped,
                   n_candidates=len(rows), n_passed=n_passed, updated_utc=utc_now())
    return {"mining_session": sdir.name, "rounds_done": state["rounds_done"], "n_candidates": len(rows),
            "n_passed": n_passed, "n_vetoed": int(state.get("n_vetoed", 0)), "spent_usd": round(spent, 6),
            "stopped": stopped}


def _placebo(cfg, paths, d, state, roles, rounds, log, cache) -> dict:
    from src.mining.placebo import g5p_for_passers, random_placebo

    ctx = _ctx(cfg, paths, log, cache)
    perms = g5p_for_passers(cfg, paths, ctx, log=log)
    rnd = random_placebo(cfg, paths, ctx, log=lambda *_: None)
    return {"g5p": [{"hash": p["hash"], "expr": p["expr"], "pass": bool(p["pass"])} for p in perms],
            "random": {"n": rnd["n"], "n_g5_pass": rnd["n_g5_pass"], "reused": bool(rnd["reused"])}}


def _confirm(cfg, paths, d, state, roles, rounds, log, cache) -> dict:
    from src.mining.confirm import ConfirmRefused, confirm
    from src.mining.pipeline import MiningError

    try:
        res = confirm(cfg, paths, log=log)
    except (MiningError, ConfirmRefused) as e:
        return {"status": "skipped", "reason": str(e)}
    return {"shortlist": res["hash"], "items": [{"hash": i["hash"], "expr": i["expr"], "confirmed": bool(i["confirmed"])}
                                                for i in res["items"]]}


def _walkforward(cfg, paths, d, state, roles, rounds, log, cache) -> dict:
    from src.eval.walkforward import walk_forward
    from src.runs import list_runs

    b = state["steps"]["baseline"]["detail"]
    runs = {r["run_id"]: r for r in list_runs(paths)}
    res = walk_forward(cfg, paths, runs[b["train_run_id"]], runs[b["validation_run_id"]])
    return {"pass": bool(res["gate"]["pass"]), "reasons": res["gate"]["reasons"], "test_years": res["test_years"],
            "chosen": res["chosen"], "reused": bool(res["reused"]), "dir": str(res["dir"])}


def _report(cfg, paths, d, state, roles, rounds, log, cache) -> dict:
    from src.research.report import write_report

    return {"file": write_report(cfg, paths, d).name}


STEP_FUNCS = {"data_check": _data_check, "baseline": _baseline, "mine": _mine, "placebo": _placebo,
              "confirm": _confirm, "walkforward": _walkforward, "report": _report}


def run_research(cfg, paths, checks: dict, provider: str | None = None, rounds: int | None = None,
                 resume: str | None = None, log=print, roles=None) -> Path:
    """Run (or resume) one research session and return its folder. `resume` is a session id or "latest"."""
    from src.engine import NotBuiltError, check_built
    from src.research.roles import get_roles

    try:
        check_built(cfg, paths)
    except NotBuiltError as e:
        raise ResearchError(f"{e}. Nothing was run") from e
    roles = roles or get_roles(cfg, checks, provider, load_env=not paths.fixture)
    if resume:
        d = latest_unfinished(paths) if resume == "latest" else research_dir(paths) / resume
        if d is None or not (d / "state.json").exists():
            raise ResearchError(f"no research session to resume ({resume}) under {research_dir(paths)}")
        state = load_state(d)
        if (state["config_hash"], state["snapshot_id"], state.get("data_hash")) != \
                (config_hash(cfg), cfg.data.snapshot_id, data_fingerprint(paths)):
            raise ResearchError(f"session {d.name} was made with another config, snapshot or data; start a new session")
    else:
        d, state = _new_session(cfg, paths, roles)
    cache: dict = {}
    for name in STEPS:
        if state["steps"].get(name, {}).get("status") in FINISHED:
            continue
        log(f"[{state['session_id']}] step {name} ...")
        try:
            detail = dict(STEP_FUNCS[name](cfg, paths, d, state, roles, rounds, log, cache))
        except Exception as e:
            state["steps"][name] = {"status": "failed", "at": utc_now(), "detail": {"error": f"{type(e).__name__}: {e}"}}
            _save(d, state)
            raise ResearchError(f"step {name} failed ({type(e).__name__}: {e}); "
                                f"resume with `research --resume {d.name}`") from e
        state["steps"][name] = {"status": detail.pop("status", "done"), "at": utc_now(), "detail": detail}
        _save(d, state)
    state["finished_utc"] = state.get("finished_utc") or utc_now()
    _save(d, state)
    return d
