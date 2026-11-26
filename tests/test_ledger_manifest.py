import json

import numpy as np
import pandas as pd
import pytest

from src.ledger import LEDGER_COLUMNS, LedgerError, append_rows, read_ledger, trials_in_period
from src.manifest import determinism_hash, sha256_file, write_run_manifest


def _row(**kw):
    base = {"run_id": "r1", "period": "train", "method": "static", "net_sharpe_m": 0.1, "status": "valid"}
    base.update(kw)
    return base


def test_append_creates_header_then_only_appends(tmp_path):
    p = tmp_path / "ledger.csv"
    append_rows(p, [_row()])
    first = p.read_bytes()
    assert first.splitlines()[0].decode() == ",".join(LEDGER_COLUMNS)
    append_rows(p, [_row(run_id="r2", method="both")])
    second = p.read_bytes()
    assert second.startswith(first)
    assert b"\r\n" not in second
    df = read_ledger(p)
    assert list(df["run_id"]) == ["r1", "r2"]


def test_unknown_column_is_rejected(tmp_path):
    with pytest.raises(LedgerError):
        append_rows(tmp_path / "l.csv", [_row(bogus=1)])


def test_tampered_header_is_refused(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("run_id,other\n", encoding="utf-8")
    with pytest.raises(LedgerError):
        append_rows(p, [_row()])


def test_trials_in_period_counts_rows_and_sharpe_variance(tmp_path):
    p = tmp_path / "l.csv"
    append_rows(p, [_row(net_sharpe_m=0.1), _row(method="both", net_sharpe_m=0.3),
                    _row(period="validation", net_sharpe_m=0.9)])
    n, v = trials_in_period(p, "train")
    assert n == 2
    assert v == pytest.approx(np.var([0.1, 0.3], ddof=1))
    assert trials_in_period(tmp_path / "missing.csv", "train") == (0, float("nan")) or \
        trials_in_period(tmp_path / "missing.csv", "train")[0] == 0


def test_determinism_hash_ignores_row_order_but_not_values():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-01"]), "id": ["B", "A"],
                       "x": [1.0, 2.0]})
    h1 = determinism_hash(df, ["date", "id"])
    h2 = determinism_hash(df.iloc[::-1], ["date", "id"])
    assert h1 == h2
    df2 = df.copy()
    df2.loc[0, "x"] = 1.0000001
    assert determinism_hash(df2, ["date", "id"]) != h1


def test_sha256_file_and_run_manifest(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    out = tmp_path / "run_manifest.json"
    write_run_manifest(out, command="backtest", cfg_dump={"a": 1}, cfg_hash="h", snapshot_id="s",
                       seed=1, started_utc="2026-01-01T00:00:00Z", outputs={"a.txt": f},
                       determinism={"a": "x"}, repo_root=tmp_path)
    m = json.loads(out.read_text(encoding="utf-8"))
    for key in ("command", "git_commit", "git_dirty", "config", "config_hash", "snapshot_id",
                "package_versions", "seed", "started_utc", "finished_utc", "outputs", "determinism"):
        assert key in m
    assert m["outputs"]["a.txt"] == sha256_file(f)
    assert "pandas" in m["package_versions"]
