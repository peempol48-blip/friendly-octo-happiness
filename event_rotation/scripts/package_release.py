"""Build a portable fixture demo. Never include inputs or research results."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from rotation.cli import verify_manifest
from rotation.config import load_config


def package():
    root = Path("artifacts/fixture")
    latest = root / (root / "LATEST").read_text().strip()
    manifest = verify_manifest(latest, load_config("configs/fixture.yaml", "fixture"))
    if manifest["mode"] != "fixture":
        raise ValueError("Fixture only")
    output = Path("dist/Event_Rotation_V3.zip")
    files = [
        Path(x)
        for x in [
            ".gitignore",
            ".streamlit/config.toml",
            ".github/workflows/ci.yml",
            "pyproject.toml",
            "uv.lock",
            "start_demo.bat",
            "dist/Event_Rotation_V3.html",
        ]
    ]
    for pattern in [
        "*.md",
        "configs/*.yaml",
        "src/rotation/*.py",
        "dashboard/*.py",
        "scripts/*.py",
        "scripts/*.ps1",
        "scripts/*.html",
        "data_templates/*.csv",
        "data_templates/*.yaml",
        "tests/*.py",
    ]:
        files.extend(sorted(Path(".").glob(pattern)))
    files.extend([root / "LATEST", latest / "manifest.json"])
    files.extend(latest / k for k in manifest["artifacts"])
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=7) as z:
        for p in files:
            z.write(p, "event_rotation/" + p.as_posix())
    with ZipFile(output) as z:
        assert not z.testzip()
        assert len(z.namelist()) == len(set(z.namelist()))
        assert (
            json.loads(z.read("event_rotation/" + (latest / "manifest.json").as_posix()))["mode"]
            == "fixture"
        )
    print(output, len(files), output.stat().st_size)


if __name__ == "__main__":
    package()
