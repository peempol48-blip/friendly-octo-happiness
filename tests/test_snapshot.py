import json

from src.data.snapshot import load_snapshot_manifest, snapshot_id_for, write_snapshot_manifest


def test_snapshot_manifest_records_hashes_urls_versions_and_data_end(tmp_path):
    snap = tmp_path / "snap"
    (snap / "raw" / "prices").mkdir(parents=True)
    (snap / "raw" / "prices" / "A.csv").write_bytes(b"Date,Close\n2020-01-02,1\n")
    (snap / "raw" / "dtb3.csv").write_bytes(b"x")
    m = write_snapshot_manifest(snap, urls={"dtb3.csv": "https://fred"}, data_end="2020-01-02")
    on_disk = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == m
    files = m["files"]
    assert set(files) == {"prices/A.csv", "dtb3.csv"}
    assert len(files["dtb3.csv"]["sha256"]) == 64
    assert files["dtb3.csv"]["url"] == "https://fred"
    assert files["prices/A.csv"]["url"] is None
    assert m["data_end"] == "2020-01-02"
    assert "pandas" in m["package_versions"] and m["created_utc"].endswith("Z")
    assert load_snapshot_manifest(snap) == m


def test_snapshot_id_is_date_plus_hash8(tmp_path):
    sid = snapshot_id_for("2026-11-27", {"a": {"sha256": "0" * 64}})
    assert sid.startswith("20261127-") and len(sid) == len("20261127-") + 8
    assert sid != snapshot_id_for("2026-11-27", {"a": {"sha256": "1" * 64}})
