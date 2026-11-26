from typer.testing import CliRunner

from run_lab import app

COMMANDS = ["fetch", "build", "backtest", "gates", "handtrace", "agent", "holdout"]


def test_help_lists_all_commands():
    r = CliRunner().invoke(app, ["--help"])
    assert r.exit_code == 0, r.output
    for c in COMMANDS:
        assert c in r.output, c


def test_each_command_has_help():
    for c in COMMANDS:
        r = CliRunner().invoke(app, [c, "--help"])
        assert r.exit_code == 0, (c, r.output)
