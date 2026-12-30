"""Local acceptance runner. Does not open real evaluation."""

import os
import subprocess
import sys
from pathlib import Path


def run(*args, allowed=(0,)):
    cmd = [sys.executable, *args]
    print("+", *cmd, flush=True)
    result = subprocess.run(cmd, check=False)
    print("exit", result.returncode, flush=True)
    if result.returncode not in allowed:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    run("-m", "rotation.cli", "run", "--config", "configs/fixture.yaml", "--mode", "fixture")
    run("-m", "pytest", "-q")
    run("-m", "ruff", "check", ".")
    run("scripts/preview.py")
    run(
        "-m",
        "rotation.cli",
        "audit",
        "--config",
        "configs/research.yaml",
        "--mode",
        "research",
        allowed=(0, 3),
    )
    print("Fixture verification passed. See artifacts/research/data_audit.json for input readiness.")
