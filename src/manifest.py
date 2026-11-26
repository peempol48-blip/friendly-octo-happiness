"""Run manifests, file hashes and determinism hashes (CLAUDE.md §14)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

PACKAGES = ["pandas", "numpy", "scipy", "statsmodels", "pyarrow", "pyyaml", "pydantic", "typer",
            "requests", "yfinance", "anthropic", "jsonschema", "streamlit", "plotly"]


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def determinism_hash(df: pd.DataFrame, keys: list[str]) -> str:
    d = df.sort_values(keys).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest()


def package_versions() -> dict[str, str]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "missing"
    return out


def git_info(repo_root) -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "nogit"
    try:
        st = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root, capture_output=True,
                            text=True, check=True).stdout
        dirty = bool(st.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = True
    return commit, dirty


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, default=str, allow_nan=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")


def write_run_manifest(path, *, command: str, cfg_dump: dict, cfg_hash: str, snapshot_id,
                       seed: int, started_utc: str, outputs: dict, determinism: dict,
                       repo_root, extra: dict | None = None) -> dict:
    commit, dirty = git_info(repo_root)
    m = {
        "command": command,
        "git_commit": commit,
        "git_dirty": dirty,
        "config": cfg_dump,
        "config_hash": cfg_hash,
        "snapshot_id": snapshot_id,
        "package_versions": package_versions(),
        "seed": seed,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "outputs": {name: sha256_file(p) for name, p in outputs.items() if Path(p).exists()},
        "determinism": determinism,
    }
    if extra:
        m.update(extra)
    write_json(path, m)
    return m
