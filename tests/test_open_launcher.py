"""One entry point, three modes: view existing real results, demo from scratch on the fixture, new real baseline."""

import os
import re
import socket
import subprocess
import sys

from src.paths import REPO


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8", "ANTHROPIC_API_KEY",
                                                           "OPENAI_API_KEY")}
    return {**env, **extra}


def _run(args, **env):
    r = subprocess.run([sys.executable, "run_lab.py", "open", *args, "--no-app"], cwd=REPO, capture_output=True,
                       env=_env(**env), timeout=900)
    return r.returncode, r.stdout.decode("utf-8") + r.stderr.decode("utf-8")


def test_demo_builds_everything_from_scratch_and_view_reads_it(tmp_path):
    root = tmp_path / "demo"
    code, out = _run(["--mode", "demo"], FACTOR_LAB_FIXTURE_ROOT=str(root))
    assert code == 0, out
    ids = re.findall(r"\d{8}T\d{6}_(?:train|validation)", out)
    assert any(i.endswith("_train") for i in ids) and any(i.endswith("_validation") for i in ids), out
    for i in ids:
        d = root / "runs" / i
        for f in ("metrics.json", "by_year.csv", "w_mom.parquet", "stock_returns.parquet"):
            assert (d / f).exists(), (i, f)
    assert "MOCK" in out
    states = list((root / "runs" / "research").glob("*/state.json"))       # the demo runs the agent's research loop
    assert len(states) == 1 and (states[0].parent / "report.md").exists()
    # mode 1 only reads: point the real root at the demo results
    code, out2 = _run(["--mode", "view"], FACTOR_LAB_REAL_ROOT=str(root))
    assert code == 0, out2
    assert any(i in out2 for i in ids)


def test_view_without_results_says_what_to_do(tmp_path):
    code, out = _run(["--mode", "view"], FACTOR_LAB_REAL_ROOT=str(tmp_path / "empty"))
    assert code != 0 and "baseline" in out


def test_baseline_refuses_until_the_human_checkpoints_hold(clean_repo, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app

    monkeypatch.setenv("FACTOR_LAB_REAL_ROOT", str(tmp_path / "real"))
    r = CliRunner().invoke(app, ["open", "--mode", "baseline", "--yes", "--no-app"])
    assert r.exit_code != 0 and "refused" in r.output


def test_free_port_skips_a_busy_port():
    from run_lab import free_port

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    busy = s.getsockname()[1]
    try:
        p = free_port(busy)
        assert p != busy
        with socket.socket() as s2:
            s2.bind(("127.0.0.1", p))
    finally:
        s.close()
