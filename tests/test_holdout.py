"""holdout_guard (CLAUDE.md §13.1, §15): refuses without tag, clean tree, hashes or TTY; runs once."""

import hashlib
import json
import shutil
import subprocess

import pytest

import src.holdout as ho
from src.holdout import HoldoutRefused, parse_plan, run_holdout_command
from src.ledger import read_ledger
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import make_synthetic


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def setup(tmp_path_factory, fx_cfg, monkeypatch):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    data_root = tmp_path_factory.mktemp("hold_data")
    make_synthetic(data_root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=data_root, fixture=True)
    build(fx_cfg, paths, "fixture", log=lambda *_: None)
    build_coverage(fx_cfg, paths)

    repo = tmp_path_factory.mktemp("hold_repo")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "config").mkdir()
    shutil.copyfile(REPO / "config" / "fixture.yaml", repo / "config" / "fixture.yaml")
    cfg_sha = _sha(repo / "config" / "fixture.yaml")
    plan = repo / "holdout_plan.md"
    plan.write_text(
        "---\n"
        "snapshot_id: fixture\n"
        "holdout_end: 2021-12-31\n"
        f"configs:\n  - path: config/fixture.yaml\n    sha256: {cfg_sha}\n"
        "  - path: config/fixture.yaml\n"
        f"    sha256: {cfg_sha}\n"
        "    experiment: {type: hold_buffer, params: {buffer: 0.25}}\n"
        "expected_direction: Momentum Q5-Q1 positive; net Sharpe of both above static\n"
        "success_criterion: G1 Momentum IC > 0 on the holdout\n"
        "approved_by_human: true\n"
        "---\n\nPlan written by the human before opening the holdout.\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "plan")
    _git(repo, "tag", "holdout-ready")
    monkeypatch.setattr(ho, "_stdin_is_tty", lambda: True)
    code = _sha(plan)[:8]
    monkeypatch.setattr(ho, "_ask", lambda prompt: code)
    return repo, plan, paths


def _run(setup):
    repo, plan, paths = setup
    return run_holdout_command(plan, repo=repo, paths=paths, log=lambda *_: None)


def test_parse_plan_requires_front_matter(tmp_path):
    p = tmp_path / "p.md"
    p.write_text("no front matter", encoding="utf-8")
    with pytest.raises(HoldoutRefused):
        parse_plan(p)


def test_refuses_without_tag_at_head(setup):
    repo, plan, paths = setup
    (repo / "note.txt").write_text("x", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "after tag")
    with pytest.raises(HoldoutRefused, match="holdout-ready"):
        _run(setup)


def test_refuses_with_dirty_tree(setup):
    repo, plan, paths = setup
    (repo / "config" / "fixture.yaml").write_text("changed", encoding="utf-8")
    with pytest.raises(HoldoutRefused, match="clean"):
        _run(setup)


def test_refuses_on_hash_mismatch(setup):
    repo, plan, paths = setup
    text = plan.read_text(encoding="utf-8").replace("sha256: ", "sha256: 0", 1)
    plan.write_text(text, encoding="utf-8")
    _git(repo, "commit", "-qam", "bad hash")
    _git(repo, "tag", "-f", "holdout-ready")
    with pytest.raises(HoldoutRefused, match="sha256"):
        _run(setup)


def test_refuses_without_tty(setup, monkeypatch):
    monkeypatch.setattr(ho, "_stdin_is_tty", lambda: False)
    with pytest.raises(HoldoutRefused, match="TTY"):
        _run(setup)


def test_refuses_wrong_confirmation_code(setup, monkeypatch):
    monkeypatch.setattr(ho, "_ask", lambda prompt: "deadbeef")
    with pytest.raises(HoldoutRefused, match="confirmation"):
        _run(setup)


def test_runs_once_writes_report_lock_and_ledger(setup):
    repo, plan, paths = setup
    out = _run(setup)
    assert (paths.holdout_lock).exists()
    assert (out / "summary.md").exists() and (out / "quarterly_returns.csv").exists()
    metrics = sorted(out.glob("metrics_*.json"))
    assert len(metrics) == 2
    m = json.loads(metrics[0].read_text(encoding="utf-8"))
    assert m["period"] == "holdout" and m["period_start"] == "2019-12-31"
    led = read_ledger(paths.ledger)
    assert set(led["period"]) == {"holdout"} and set(led["status"]) == {"holdout"}
    with pytest.raises(HoldoutRefused, match="lock"):
        _run(setup)
