"""Agent demo runner (CLAUDE.md §12): one experiment, one parent, one changed rule.

Rejects any proposal outside the registry, for a period other than validation, a duplicate, or one
over the session budget (budget_per_session experiments per parent run). A rejected proposal is
written to the ledger with status `rejected`. An accepted one runs S3-S11 on validation (ledgered as
actor `agent`), then gets a placeholder-only memo, memo checks, a reviewer verdict and gate G4.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import jsonschema
import numpy as np
import pandas as pd

from src.agent.check_memo import check_rendered, check_template, param_tokens
from src.agent.llm import PROPOSAL_SCHEMA, ProposalError, get_agent, get_reviewer
from src.agent.memo import MEMO_TEMPLATE, fill_text_fields, memo_context, render
from src.agent.registry import allowed, in_registry
from src.agent.report import build_agent_input
from src.config import config_hash
from src.eval.metrics import write_metrics
from src.eval.robust import sharpe, sharpe_diff_test
from src.gates import g4_gate
from src.ledger import append_rows, read_ledger
from src.manifest import git_info, sha256_file, utc_now, write_json
from src.runs import data_fingerprint, list_runs, load_metrics, reusable_pair

G4_METHOD = "static"


class ProposalRejected(Exception):
    pass


@dataclass
class AgentResult:
    run_id: str
    run_dir: Path
    mock: bool
    proposal: dict
    g4: dict
    review: dict
    memo_ok: bool
    source: str = ""
    why: str = ""


def _params_json(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def validate_proposal(cfg, paths, proposal: dict) -> None:
    if proposal.get("period") != cfg.agent.allowed_period:
        raise ProposalRejected(f"period {proposal.get('period')!r} is not allowed (only {cfg.agent.allowed_period})")
    try:
        jsonschema.validate(proposal, PROPOSAL_SCHEMA)
    except jsonschema.ValidationError as e:
        raise ProposalRejected(f"schema: {e.message}") from e
    if not in_registry(cfg, proposal["experiment"]):
        raise ProposalRejected(f"experiment {proposal['experiment']} is outside the registry {allowed(cfg)}")
    parent = [r for r in list_runs(paths) if r["run_id"] == proposal["parent_run_id"]]
    if not parent:
        raise ProposalRejected(f"parent run {proposal['parent_run_id']!r} not found")
    p = parent[0]
    if p["period"] != "validation" or p["experiment"] != "baseline" or not p["g0"]:
        raise ProposalRejected("parent must be a valid baseline validation run")
    led = read_ledger(paths.ledger)
    if len(led):
        mine = led[(led["actor"] == "agent") & (led["parent_run_id"].astype(str) == p["run_id"])
                   & (led["status"] != "rejected")]
        same = mine[(mine["experiment_type"] == proposal["experiment"]["type"])
                    & (mine["params_json"].astype(str) == _params_json(proposal["experiment"]["params"]))]
        if len(same):
            raise ProposalRejected("duplicate: this experiment already ran on this parent")
        if mine["run_id"].nunique() >= cfg.agent.budget_per_session:
            raise ProposalRejected(f"budget: {cfg.agent.budget_per_session} experiment(s) per parent already used")


def compute_vs_parent(cfg, parent_dir: Path, variant_dir: Path, method: str = G4_METHOD) -> dict:
    def series(d):
        mr = pd.read_parquet(Path(d) / "monthly_returns.parquet")
        mr = mr[(mr["method"] == method) & (mr["cost_bps"] == float(cfg.costs_bps.base)) & (mr["haircut"] == "base")]
        return mr.set_index("date")["excess"]

    v, p = series(variant_dir).sort_index(), series(parent_dir).sort_index()
    if v.empty or not v.index.is_unique or not v.index.equals(p.index):
        raise ProposalRejected("parent and variant must have the same distinct holding months")
    bc = cfg.evaluation.bootstrap
    t = sharpe_diff_test(v.values, p.values, block=bc.block_months, n_boot=bc.n, seed=cfg.seed + 300)
    halves = []
    for lo, hi in cfg.evaluation.subperiods.validation:
        m = (v.index >= pd.Timestamp(lo)) & (v.index <= pd.Timestamp(hi))
        halves.append(sharpe(v[m].values) - sharpe(p[m].values) if m.sum() >= 3 else float("nan"))
    return {"method": method, "diff": t["diff"], "diff_ann": t["diff"] * np.sqrt(12) if np.isfinite(t["diff"]) else None,
            "p_one_sided": t["p_one_sided"], "ci90": t["ci90"], "n_boot": t["n_boot"], "n_months": t["n"],
            "halves": halves, "parent_run_id": Path(parent_dir).name}


def _ledger_rejection(cfg, paths, proposal: dict, reason: str, cost: float) -> None:
    commit, _ = git_info(paths.repo)
    exp = proposal.get("experiment") or {}
    append_rows(paths.ledger, [{
        "run_id": f"rejected_{utc_now().replace(':', '').replace('-', '')}", "created_utc": utc_now(),
        "git_commit": commit, "config_hash": config_hash(cfg), "snapshot_id": cfg.data.snapshot_id,
        "period": proposal.get("period", ""), "actor": "agent", "experiment_type": exp.get("type", ""),
        "params_json": _params_json(exp.get("params", {})), "parent_run_id": proposal.get("parent_run_id", ""),
        "method": "", "cost_bps": cfg.costs_bps.base, "haircut": "base", "g0_pass": False, "status": "rejected",
        "llm_cost_usd": cost, "notes": reason[:500]}])


def _update_outputs(directory: Path, *names: str) -> None:
    """Update only the files written by the agent, preserving engine hashes and provenance."""
    path = directory / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"].update({name: sha256_file(directory / name) for name in names})
    tmp = path.with_suffix(".json.tmp")
    write_json(tmp, manifest)
    tmp.replace(path)


def run_agent_demo(cfg, paths, checks: dict, log=print, agent=None, provider: str | None = None) -> AgentResult:
    from src.engine import run_backtest

    pair = reusable_pair(paths, cfg)
    if pair is None or not pair[1]["data_hash"]:
        raise ProposalRejected("parent: run both baselines on the current data and config first")
    tr, va = pair
    for run in pair:
        directory = run["dir"]
        manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
        for name in ("metrics.json", "monthly_returns.parquet"):
            if manifest["outputs"].get(name) != sha256_file(directory / name):
                raise ProposalRejected(f"parent: {directory.name} has unverified {name}")
    train_m, parent_m = load_metrics(tr["dir"]), load_metrics(va["dir"])
    agent_input = build_agent_input(train_m, parent_m, allowed(cfg))
    agent = agent or get_agent(cfg, checks, load_env=not paths.fixture, provider=provider)
    source = agent.label
    log(f"agent: {source}; parent {va['run_id']}" + (f" (mock because {agent.why})" if agent.mock else ""))
    try:
        proposal, cost = agent.propose(agent_input, cfg)
    except ProposalError as e:
        _ledger_rejection(cfg, paths, {"parent_run_id": va["run_id"], "period": "validation"}, f"proposal: {e}", 0.0)
        raise ProposalRejected(f"proposal: {e}") from e
    try:
        validate_proposal(cfg, paths, proposal)
        if proposal["parent_run_id"] != va["run_id"] or data_fingerprint(paths) != va["data_hash"]:
            raise ProposalRejected("parent or data changed during proposal")
    except ProposalRejected as e:
        _ledger_rejection(cfg, paths, proposal, str(e), cost)
        raise
    res = run_backtest(cfg, paths, "validation", actor="agent", experiment=proposal["experiment"],
                       parent_run_id=proposal["parent_run_id"], llm_cost_usd=cost,
                       notes=f"agent {source}", log=log)
    d = res.run_dir
    manifest = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("data_hash") != va["data_hash"]:
        raise ProposalRejected("parent and variant used different data")
    variant = load_metrics(d)
    variant["vs_parent"] = compute_vs_parent(cfg, va["dir"], d)
    variant = write_metrics(d / "metrics.json", variant, paths.repo)
    _update_outputs(d, "metrics.json")

    g4_pre = g4_gate(cfg, variant, {"veto": False})
    text_t = fill_text_fields(MEMO_TEMPLATE, proposal)
    problems = check_template(text_t, allowed=param_tokens(proposal["experiment"]["params"]))
    rendered = render(text_t, memo_context(proposal, parent_m, variant, g4_pre, source))
    problems += check_rendered(rendered)
    reviewer = get_reviewer(agent, cfg)
    review = reviewer.review(rendered, {"G4_before_review": g4_pre})
    g4 = g4_gate(cfg, variant, review)
    if problems:
        g4["pass"] = False
        g4["reasons"].append("memo rejected by check_memo: " + "; ".join(problems))
    g4["memo_ok"] = not problems
    g4["mock"] = bool(agent.mock)
    write_json(d / "agent_input.json", agent_input)
    write_json(d / "proposal.json", {**proposal, "source": source, "mock": bool(agent.mock), "llm_cost_usd": cost,
                                     "provider": agent.provider, "model": agent.model,
                                     "reviewer": getattr(reviewer, "name", "mock"),
                                     "mock_reason": agent.why if agent.mock else ""})
    (d / "memo_template.md").write_text(text_t, encoding="utf-8", newline="\n")
    (d / "memo.md").write_text(rendered, encoding="utf-8", newline="\n")
    write_json(d / "memo_check.json", {"ok": not problems, "problems": problems})
    write_json(d / "review.json", review)
    write_json(d / "g4.json", g4)
    _update_outputs(d, "agent_input.json", "proposal.json", "memo_template.md", "memo.md",
                    "memo_check.json", "review.json", "g4.json")
    return AgentResult(run_id=res.run_id, run_dir=d, mock=bool(agent.mock), proposal=proposal, g4=g4,
                       review=review, memo_ok=not problems, source=source, why=agent.why)
