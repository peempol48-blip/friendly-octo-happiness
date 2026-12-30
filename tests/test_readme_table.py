"""The README results block is generated from run files; rewriting it changes nothing else."""

import json

import pytest

from src.research.readme import END, START, readme_results_block, update_readme


def test_readme_block_numbers_equal_metrics(fx_pair, fx_cfg):
    paths, tr, va = fx_pair
    block = readme_results_block(fx_cfg, paths)
    assert block.startswith(START) and block.rstrip().endswith(END)
    mt = json.loads((tr["dir"] / "metrics.json").read_text(encoding="utf-8"))
    mv = json.loads((va["dir"] / "metrics.json").read_text(encoding="utf-8"))
    row = next(x for x in block.splitlines() if x.startswith("| Momentum mean IC (NW t) |"))
    assert f"{mt['factors']['mom']['ic']['mean']:.4f} ({mt['factors']['mom']['ic']['nw_t']:.2f})" in row
    assert f"{mv['factors']['mom']['ic']['mean']:.4f} ({mv['factors']['mom']['ic']['nw_t']:.2f})" in row
    row = next(x for x in block.splitlines() if x.startswith("| static mix, net Sharpe per year |"))
    assert f"{mt['methods']['static']['net']['sharpe_ann']:.2f}" in row
    assert tr["run_id"] in block and va["run_id"] in block
    gates = json.loads((va["dir"] / "gates.json").read_text(encoding="utf-8")) if (va["dir"] / "gates.json").exists() \
        else None
    if gates:
        assert ("G1 Momentum " + ("PASS" if gates["G1"]["mom"]["pass"] else "FAIL")) in block
    surv = json.loads((paths.reports / "survivorship.json").read_text(encoding="utf-8"))
    assert f"exit coverage {surv['exit_coverage']:.3f}" in block


def test_readme_block_is_idempotent(fx_pair, fx_cfg, tmp_path):
    paths, _tr, _va = fx_pair
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\nintro\n\n{START}\nSTALE-BLOCK\n{END}\n\n## After\ntext\n", encoding="utf-8", newline="\n")
    block = readme_results_block(fx_cfg, paths)
    assert update_readme(readme, block) is True
    once = readme.read_bytes()
    assert update_readme(readme, block) is False and readme.read_bytes() == once       # nothing to change
    text = once.decode("utf-8")
    assert text.startswith("# Title\n\nintro\n\n") and text.endswith("\n\n## After\ntext\n") and "STALE-BLOCK" not in text
    assert b"\r\n" not in once and text.count(START) == 1 and text.count(END) == 1
    bare = tmp_path / "bare.md"
    bare.write_text("# no markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RESULTS"):
        update_readme(bare, block)


def test_readme_states_the_survivorship_limit_when_flagged(fx_pair, fx_cfg):
    paths, _tr, _va = fx_pair
    p = paths.reports / "survivorship.json"
    keep = p.read_bytes()
    try:
        s = json.loads(keep)
        p.write_text(json.dumps({**s, "survivor_only": False}), encoding="utf-8")
        assert "not testable on this data" not in readme_results_block(fx_cfg, paths)
        p.write_text(json.dumps({**s, "survivor_only": True}), encoding="utf-8")
        assert "not testable on this data" in readme_results_block(fx_cfg, paths)
    finally:
        p.write_bytes(keep)


def test_cli_readme_table_fixture_prints_and_never_writes_the_readme(fx_pair, monkeypatch):
    from typer.testing import CliRunner

    from run_lab import app
    from src.paths import REPO

    paths, tr, _va = fx_pair
    before = (REPO / "README.md").read_bytes()
    monkeypatch.setenv("FACTOR_LAB_FIXTURE_ROOT", str(paths.root))
    r = CliRunner().invoke(app, ["readme-table", "--fixture"])
    assert r.exit_code == 0, r.output
    assert tr["run_id"] in r.output and START in r.output and (REPO / "README.md").read_bytes() == before


def test_a_mock_agent_result_is_labelled_wherever_g4_is_printed(fx_pair, fx_cfg):
    from src.gates import explain

    paths, _, va = fx_pair
    f = va["dir"] / "gates.json"
    raw = f.read_bytes()
    report = json.loads(raw)
    assert "G4" not in readme_results_block(fx_cfg, paths)                    # no experiment, no line
    try:
        for mock in (True, False):
            report["G4"] = {"pass": True, "reasons": [], "mock": mock}
            f.write_text(json.dumps(report), encoding="utf-8")
            line = next(x for x in readme_results_block(fx_cfg, paths).splitlines() if "G4" in x)
            assert "PASS" in line.upper() and ("MOCK" in line) == mock
            assert ("MOCK" in explain(report)[-1]) == mock
    finally:
        f.write_bytes(raw)
