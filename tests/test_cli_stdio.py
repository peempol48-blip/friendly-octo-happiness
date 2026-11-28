"""Windows: Thai output must not crash the CLI when stdout is a pipe or a file (Python then uses cp1252).

Found when the real `build` was run with output redirected: it wrote every file, then crashed printing the
Thai coverage banner (UnicodeEncodeError) and exited 1.
"""

import os
import subprocess
import sys

from src.paths import REPO

THAI = "ข้อสรุปใช้ได้กับหุ้นที่มีข้อมูลเท่านั้น"


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    return {**env, **extra}


def test_configure_stdio_lets_thai_through_a_pipe():
    code = f"import run_lab, typer; run_lab.configure_stdio(); typer.echo({THAI!r})"
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, env=_env())
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert r.stdout.decode("utf-8").strip() == THAI


def test_cli_main_prints_thai_through_a_pipe(fx_built):
    # a formula named in Thai is rejected by the parser, and the CLI echoes it back
    r = subprocess.run([sys.executable, "run_lab.py", "mine", "eval", "--expr", "ข้อ", "--fixture"], cwd=REPO,
                       capture_output=True, env=_env(FACTOR_LAB_FIXTURE_ROOT=str(fx_built.root)))
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    out = r.stdout.decode("utf-8")
    assert "ข้อ" in out and "rejected" in out
