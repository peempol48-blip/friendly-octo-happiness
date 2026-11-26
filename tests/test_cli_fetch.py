import json

from typer.testing import CliRunner

from run_lab import app
from src.paths import get_paths


def test_paths_separate_fixture_from_real(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(tmp_path / "fx"))
    real = get_paths(fixture=False)
    fx = get_paths(fixture=True)
    assert fx.root == tmp_path / "fx"
    assert fx.ledger == tmp_path / "fx" / "runs" / "ledger.csv"
    assert real.ledger.name == "ledger.csv" and real.root != fx.root
    assert fx.config.name == "fixture.yaml" and real.config.name == "experiment.yaml"
    assert real.holdout_panel.as_posix().endswith("holdout/panel_holdout.parquet")


def test_fetch_fixture_writes_snapshot_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(tmp_path))
    r = CliRunner().invoke(app, ["fetch", "--fixture"])
    assert r.exit_code == 0, r.output
    snap = tmp_path / "data" / "snapshots" / "fixture"
    assert (snap / "manifest.json").exists()
    rm = json.loads((snap / "run_manifest.json").read_text(encoding="utf-8"))
    assert rm["command"].startswith("fetch")
    assert str(snap) in r.output


def test_build_fixture_writes_panel_coverage_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(tmp_path))
    runner = CliRunner()
    assert runner.invoke(app, ["fetch", "--fixture"]).exit_code == 0
    r = runner.invoke(app, ["build", "--fixture"])
    assert r.exit_code == 0, r.output
    for rel in ("data/processed/panel_dev.parquet", "data/processed/universe.parquet",
                "data/processed/run_manifest.json", "reports/coverage_report.html",
                "holdout/panel_holdout.parquet", "data/ticker_map_candidates.csv"):
        assert (tmp_path / rel).exists(), rel
    assert "coverage_report.html" in r.output


def test_build_real_refuses_without_snapshot_id(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTOR_LAB_REAL_ROOT", str(tmp_path))
    r = CliRunner().invoke(app, ["build"])
    assert r.exit_code != 0
    assert "snapshot_id" in r.output
