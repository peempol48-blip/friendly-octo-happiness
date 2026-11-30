"""E7.3 research loop: fixed step order, resume without new trials, crash recovery, veto tracing, CLI guards."""

import json
import os
import subprocess
import sys

import pytest

from src.ledger import read_ledger
from src.mining.miner import MockMiner
from src.paths import REPO, Paths
from src.research.loop import STEPS, ResearchError, latest_unfinished, run_research
from src.research.roles import MockAnalyst, MockCritic, Roles
from tests.fixtures.make_synthetic import PLANTED, make_synthetic

QUIET = lambda *_: None  # noqa: E731


class ListMiner(MockMiner):
    """Mock proposer with its own formula list (the fixture config list contains a sign-flipped twin of the
    planted formula, which drops the passer's DSR at freeze time; QUESTIONS.md R19)."""

    label = "MOCK MINER (test list)"

    def __init__(self, exprs):
        super().__init__()
        self.exprs = list(exprs)

    def propose_factors(self, inp, cfg, max_usd, tried=frozenset()):
        todo = [e for e in self.exprs if e not in tried][: inp["n_formulas"]]
        return [{"expression": e, "hypothesis": "Fixed formula from the test list (no LLM).",
                 "rationale": "Used to test the research loop."} for e in todo], 0.0


def _roles(exprs, critic=None, analyst=None):
    return Roles(ListMiner(exprs), critic or MockCritic(), analyst or MockAnalyst(), True, "test", "mock")


def _state(d):
    return json.loads((d / "state.json").read_text(encoding="utf-8"))


def _trace(d):
    return [json.loads(x) for x in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def _mined(paths, d):
    led = read_ledger(paths.ledger)
    return led[led["run_id"].astype(str).str.startswith(_state(d)["mining_session"] + "_")]


@pytest.fixture(scope="module")
def planted(tmp_path_factory, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    root = tmp_path_factory.mktemp("research")
    make_synthetic(root, seed=fx_cfg.seed, planted="reversal")
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=QUIET)
    build_coverage(fx_cfg, paths)
    return paths


@pytest.fixture(scope="module")
def first(planted, fx_cfg):
    return run_research(fx_cfg, planted, {}, roles=_roles([PLANTED["reversal"], "-ts_mean(ret, 5)"]), log=QUIET)


def test_mock_research_runs_every_step(planted, first):
    st = _state(first)
    assert set(st["steps"]) == set(STEPS)          # state.json is written with sorted keys
    assert {s["status"] for s in st["steps"].values()} <= {"done", "skipped"}
    assert st["steps"]["confirm"]["status"] == "done", st["steps"]["confirm"]
    assert st["steps"]["baseline"]["detail"]["reused"] is False and st["mock"] is True
    for f in ("state.json", "trace.jsonl", "lessons.md", "report.md"):
        assert (first / f).exists(), f
    rows = _mined(planted, first)
    assert len(rows) == 2 and rows["notes"].astype(str).str.startswith("G5 PASS").any()
    assert (planted.reports / "survivorship.json").exists()
    assert st["steps"]["walkforward"]["detail"]["test_years"] == ["2017", "2018", "2019"]
    assert latest_unfinished(planted) is None
    report = (first / "report.md").read_text(encoding="utf-8")
    assert "was frozen and checked on validation once" in report and f"`{PLANTED['reversal']}`" in report
    assert "passed G5 on train" in report and "| yes |" in report and "MOCK" in report


def test_resume_adds_no_ledger_rows(planted, first, fx_cfg):
    before = len(read_ledger(planted.ledger))
    at = {k: v["at"] for k, v in _state(first)["steps"].items()}
    again = run_research(fx_cfg, planted, {}, resume=first.name, roles=_roles(["-ts_sum(ret, 9)"]), log=QUIET)
    assert again == first and len(read_ledger(planted.ledger)) == before
    assert {k: v["at"] for k, v in _state(first)["steps"].items()} == at      # no finished step ran again


def test_crash_mid_round_resumes_at_the_next_round(planted, first, fx_cfg):
    class Boom(MockAnalyst):
        def __init__(self):
            self.calls = 0

        def summarize(self, round_rows, lessons, cfg, max_usd):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("analyst crashed")
            return super().summarize(round_rows, lessons, cfg, max_usd)

    exprs = [f"-ts_sum(ret, {n})" for n in (7, 11, 13, 17, 23, 29)]        # per_round = 4: rounds of 4 and 2
    with pytest.raises(ResearchError, match="mine"):
        run_research(fx_cfg, planted, {}, roles=_roles(exprs, analyst=Boom()), log=QUIET)
    d = latest_unfinished(planted)
    st = _state(d)
    assert st["steps"]["mine"]["status"] == "failed" and st["rounds_done"] == 1
    assert st["steps"]["baseline"]["detail"]["reused"] is True             # the pair of the first session
    run_research(fx_cfg, planted, {}, resume=d.name, roles=_roles(exprs), log=QUIET)
    st = _state(d)
    assert {s["status"] for s in st["steps"].values()} <= {"done", "skipped"} and latest_unfinished(planted) is None
    rows = _mined(planted, d)
    assert len(rows) == 6 and rows["run_id"].is_unique                     # round 1 was not evaluated twice
    assert sorted(json.loads(x)["expr"] for x in rows["params_json"]) == sorted(exprs)


def test_no_passer_still_finishes(fx_pair, fx_cfg):
    paths, tr, va = fx_pair
    d = run_research(fx_cfg, paths, {}, roles=_roles(["ts_max(ret, 10) - ts_max(ret, 11)", "ts_rank(adj_low, 7)"]),
                     log=QUIET)
    st = _state(d)
    assert {s["status"] for s in st["steps"].values()} <= {"done", "skipped"}
    assert st["steps"]["confirm"]["status"] == "skipped" and "G5" in st["steps"]["confirm"]["detail"]["reason"]
    assert st["steps"]["baseline"]["detail"] == {"train_run_id": tr["run_id"], "validation_run_id": va["run_id"],
                                                 "reused": True}
    assert (d / "report.md").exists() and st["steps"]["mine"]["detail"]["n_passed"] == 0


def test_vetoed_formula_is_traced_but_not_a_trial(fx_pair, fx_cfg):
    class VetoFirst(MockCritic):
        def review(self, items, tried, cfg, max_usd):
            out, cost = super().review(items, tried, cfg, max_usd)
            out[0] = {"index": 0, "veto": True, "reason": "the formula does not measure the stated idea"}
            return out, cost

    paths, _tr, _va = fx_pair
    d = run_research(fx_cfg, paths, {}, roles=_roles(["-ts_sum(ret, 31)", "-ts_sum(ret, 37)"], critic=VetoFirst()),
                     log=QUIET)
    rows = _mined(paths, d)
    assert len(rows) == 1 and "-ts_sum(ret, 37)" in rows.iloc[0]["params_json"]
    events = _trace(d)
    vetoed = [e for e in events if e.get("verdict") == "vetoed"]
    assert [e["formula"] for e in vetoed] == ["-ts_sum(ret, 31)"] and "stated idea" in vetoed[0]["reason"]
    assert _state(d)["steps"]["mine"]["detail"]["n_vetoed"] == 1


def test_resume_refuses_a_session_of_another_config(fx_pair, fx_cfg):
    paths, _tr, _va = fx_pair
    d = latest_unfinished(paths)
    assert d is None
    done = sorted((paths.runs / "research").iterdir())[-1]
    other = fx_cfg.model_copy(update={"seed": fx_cfg.seed + 1})
    with pytest.raises(ResearchError, match="config"):
        run_research(other, paths, {}, resume=done.name, roles=_roles([]), log=QUIET)


def test_real_research_refuses_without_addenda(clean_repo, tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner

    from run_lab import app

    def git(*a):
        subprocess.run(["git", *a], cwd=clean_repo, check=True, capture_output=True)

    (clean_repo / "human_checks.yaml").write_text(yaml.safe_dump(
        {"prereg_approved": True, "ticker_map_confirmed": True, "coverage_accepted": True}), encoding="utf-8")
    (clean_repo / "prereg.md").write_text("# prereg\n\n## Addendum E5\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "checks")
    git("tag", "prereg-v1")
    monkeypatch.setenv("FACTOR_LAB_REAL_ROOT", str(tmp_path / "real"))
    r = CliRunner().invoke(app, ["research", "--yes"])
    assert r.exit_code != 0 and "Addendum E6" in r.output and "Addendum E7" in r.output


def test_cli_research_prints_thai_through_a_pipe(fx_pair):
    paths, _tr, _va = fx_pair
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8", "ANTHROPIC_API_KEY",
                                                           "OPENAI_API_KEY")}
    r = subprocess.run([sys.executable, "run_lab.py", "research", "--fixture", "--provider", "mock"], cwd=REPO,
                       capture_output=True, env={**env, "FACTOR_LAB_FIXTURE_ROOT": str(paths.root)}, timeout=900)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    out = r.stdout.decode("utf-8")
    assert "วงจรวิจัย" in out and "MOCK" in out and "report.md" in out
