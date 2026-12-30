import json

from typer.testing import CliRunner

from run_lab import app
from src.manifest import sha256_file


def _fixture_root(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(tmp_path))
    r = CliRunner()
    assert r.invoke(app, ["fetch", "--fixture"]).exit_code == 0
    assert r.invoke(app, ["build", "--fixture"]).exit_code == 0
    return r


def test_backtest_and_gates_fixture_flow(tmp_path, monkeypatch):
    r = _fixture_root(tmp_path, monkeypatch)
    g = r.invoke(app, ["gates", "--latest", "--fixture"])
    assert g.exit_code != 0 and "no valid" in g.output.lower()
    for period in ("train", "validation"):
        b = r.invoke(app, ["backtest", "--period", period, "--fixture"])
        assert b.exit_code == 0, b.output
        assert "metrics.json" in b.output
    g = r.invoke(app, ["gates", "--latest", "--fixture"])
    assert g.exit_code == 0, g.output
    assert "G1 Momentum" in g.output and "G3a" in g.output
    runs = sorted((tmp_path / "runs").glob("*_validation"))
    rep = json.loads((runs[-1] / "gates.json").read_text(encoding="utf-8"))
    assert set(rep) >= {"G0", "G1", "G3a", "G3b"}
    gm = json.loads((runs[-1] / "gates_run_manifest.json").read_text(encoding="utf-8"))
    assert gm["command"].startswith("gates") and "gates.json" in gm["outputs"]


def test_backtest_rejects_bad_period(tmp_path, monkeypatch):
    r = _fixture_root(tmp_path, monkeypatch)
    b = r.invoke(app, ["backtest", "--period", "holdout", "--fixture"])
    assert b.exit_code != 0


def test_real_backtest_refuses_until_checkpoints(tmp_path, monkeypatch, clean_repo):
    monkeypatch.setenv("FACTOR_LAB_REAL_ROOT", str(tmp_path))
    r = CliRunner()
    for args in (["backtest", "--period", "train"], ["gates", "--latest"], ["agent"]):
        out = r.invoke(app, args)
        assert out.exit_code != 0, args
        assert "refused" in out.output
    assert not (tmp_path / "runs" / "ledger.csv").exists()


def test_handtrace_cli_fixture(tmp_path, monkeypatch):
    r = _fixture_root(tmp_path, monkeypatch)
    out = r.invoke(app, ["handtrace", "--date", "2017-06-30", "--n", "3", "--fixture"])
    assert out.exit_code == 0, out.output
    d = tmp_path / "reports" / "hand_trace" / "2017-06-30"
    m = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["command"].startswith("handtrace") and "summary.csv" in m["outputs"]
    bad = r.invoke(app, ["handtrace", "--fixture"])  # default 2010-12-31 is outside the fixture
    assert bad.exit_code != 0 and "no universe month-end" in bad.output


def test_agent_cli_fixture_mock_and_gates_g4(tmp_path, monkeypatch):
    r = _fixture_root(tmp_path, monkeypatch)
    for period in ("train", "validation"):
        assert r.invoke(app, ["backtest", "--period", period, "--fixture"]).exit_code == 0
    bad = r.invoke(app, ["agent", "--fixture", "--provider", "gemini"])
    assert bad.exit_code != 0 and "provider" in bad.output.lower()
    a = r.invoke(app, ["agent", "--fixture", "--provider", "openai"])
    assert a.exit_code == 0, a.output
    assert "MOCK AGENT" in a.output and "G4:" in a.output
    assert "agent_real_allowed" in a.output  # says why the real GPT call was not made
    d = sorted(p for p in (tmp_path / "runs").iterdir() if (p / "g4.json").exists())[-1]
    out = json.loads((d / "agent_manifest.json").read_text(encoding="utf-8"))["outputs"]
    assert {"metrics.json", "agent_input.json", "memo_template.md", "memo_check.json", "memo.md", "proposal.json",
            "review.json", "g4.json"} == set(out)
    assert all(sha256_file(d / n) == h for n, h in out.items())
    parent = next(p for p in (tmp_path / "runs").glob("*_validation") if not (p / "g4.json").exists())
    assert json.loads((parent / "gates.json").read_text(encoding="utf-8"))["G4"]["run_id"] == d.name
    gm = json.loads((parent / "gates_run_manifest.json").read_text(encoding="utf-8"))
    assert all(sha256_file(parent / n) == h for n, h in gm["outputs"].items()) and "gates.json" in gm["outputs"]
    again = r.invoke(app, ["agent", "--fixture"])
    assert again.exit_code != 0 and "rejected" in again.output
    g = r.invoke(app, ["gates", "--latest", "--fixture"])
    assert g.exit_code == 0 and "G4 agent variant" in g.output


def test_holdout_cli_refuses_without_tag(tmp_path, monkeypatch, clean_repo):
    monkeypatch.setenv("FACTOR_LAB_REAL_ROOT", str(tmp_path))
    plan = tmp_path / "plan.md"
    plan.write_text("---\nsnapshot_id: x\nholdout_end: 2026-01-30\nconfigs: [{path: config/experiment.yaml, "
                    "sha256: abc}]\nexpected_direction: up\nsuccess_criterion: G1\napproved_by_human: true\n---\n",
                    encoding="utf-8")
    out = CliRunner().invoke(app, ["holdout", "--plan", str(plan)])
    assert out.exit_code != 0 and "holdout-ready" in out.output
    assert not (tmp_path / "holdout" / ".lock").exists()
