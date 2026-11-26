"""Raw-data snapshots (CLAUDE.md §9.2): data/snapshots/<YYYYMMDD-hash8>/raw/ + manifest.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.manifest import package_versions, sha256_file, utc_now, write_json


def _raw_files(raw: Path) -> list[Path]:
    return sorted(p for p in raw.rglob("*") if p.is_file())


def write_snapshot_manifest(snap, urls: dict, data_end: str, extra: dict | None = None) -> dict:
    snap = Path(snap)
    raw = snap / "raw"
    files = {}
    for p in _raw_files(raw):
        rel = p.relative_to(raw).as_posix()
        files[rel] = {"sha256": sha256_file(p), "url": urls.get(rel), "bytes": p.stat().st_size}
    m = {
        "created_utc": utc_now(),
        "data_end": data_end,
        "package_versions": package_versions(),
        "files": files,
    }
    if extra:
        m.update(extra)
    write_json(snap / "manifest.json", m)
    return json.loads((snap / "manifest.json").read_text(encoding="utf-8"))


def load_snapshot_manifest(snap) -> dict:
    return json.loads((Path(snap) / "manifest.json").read_text(encoding="utf-8"))


def snapshot_id_for(day: str, files: dict) -> str:
    digest = hashlib.sha256(
        "".join(f"{k}:{v['sha256']}\n" for k, v in sorted(files.items())).encode("utf-8")
    ).hexdigest()
    return f"{day.replace('-', '')}-{digest[:8]}"
