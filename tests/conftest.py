"""Shared offline fixture: one synthetic market, built once per test session."""

from __future__ import annotations

import pytest

from src.config import load_config
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import make_synthetic


@pytest.fixture(scope="session")
def fx_cfg():
    return load_config(REPO / "config" / "fixture.yaml")


@pytest.fixture(scope="session")
def fx_raw(tmp_path_factory, fx_cfg):
    root = tmp_path_factory.mktemp("fx")
    make_synthetic(root, seed=fx_cfg.seed)
    return Paths(repo=REPO, root=root, fixture=True)


@pytest.fixture(scope="session")
def fx_built(fx_raw, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    build(fx_cfg, fx_raw, snapshot_id="fixture")
    build_coverage(fx_cfg, fx_raw)
    return fx_raw


@pytest.fixture(autouse=True)
def _isolate_human_state(tmp_path_factory, monkeypatch):
    """Tests never read the human's real human_checks.yaml and never see real API keys, so results do not
    depend on (and can never spend money because of) the human's checkpoint state or .env."""
    from src.checkpoints import create_human_checks

    d = tmp_path_factory.mktemp("checks")
    create_human_checks(d / "human_checks.yaml")
    monkeypatch.setattr(Paths, "human_checks", property(lambda self: d / "human_checks.yaml"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def clean_repo(tmp_path_factory, monkeypatch):
    """A git repo with default (all false) human checks and no tags, used as REPO by the CLI guards."""
    import subprocess

    from src.checkpoints import create_human_checks

    repo = tmp_path_factory.mktemp("repo")
    for args in (["init", "-q", "-b", "main"], ["config", "user.email", "t@example.com"],
                 ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    create_human_checks(repo / "human_checks.yaml")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True, capture_output=True)
    monkeypatch.setattr("src.paths.REPO", repo)
    return repo


@pytest.fixture(scope="session")
def fx_pair(tmp_path_factory, fx_cfg):
    """A fixture root with one valid baseline pair (train + validation). Shared by the E7 tests: they may add
    files and ledger rows next to it, so assert on differences, never on absolute ledger counts."""
    from src.data.build_panel import build
    from src.data.coverage import build_coverage
    from src.engine import run_backtest
    from src.runs import latest_pair

    root = tmp_path_factory.mktemp("pair")
    make_synthetic(root, seed=fx_cfg.seed)
    paths = Paths(repo=REPO, root=root, fixture=True)
    build(fx_cfg, paths, "fixture", log=lambda *_: None)
    build_coverage(fx_cfg, paths)
    run_backtest(fx_cfg, paths, "train", log=lambda *_: None)
    run_backtest(fx_cfg, paths, "validation", log=lambda *_: None)
    tr, va = latest_pair(paths)
    from src.data.survivorship import build_survivorship
    from src.runs import write_gates_report

    write_gates_report(fx_cfg, paths, tr, va)      # gates.json and diagnostics_posthoc.json, as `gates` writes them
    build_survivorship(fx_cfg, paths)              # reports/survivorship.json, as `build` writes it
    return paths, tr, va
