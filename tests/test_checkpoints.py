import subprocess

import pytest
import yaml

from src.checkpoints import (
    DEFAULT_CHECKS,
    CheckpointError,
    create_human_checks,
    load_checks,
    require_real_data_ready,
)


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def _repo(tmp_path, flags=None, tag=False):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    checks = dict(DEFAULT_CHECKS)
    checks.update(flags or {})
    (tmp_path / "human_checks.yaml").write_text(yaml.safe_dump(checks), encoding="utf-8")
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    if tag:
        _git(tmp_path, "tag", "prereg-v1")
    return tmp_path


ALL_TRUE = {"prereg_approved": True, "ticker_map_confirmed": True, "coverage_accepted": True}


def test_refuses_when_flags_false(tmp_path):
    root = _repo(tmp_path, tag=True)
    with pytest.raises(CheckpointError) as e:
        require_real_data_ready(root)
    assert "prereg_approved" in str(e.value)


def test_refuses_without_tag_even_if_flags_true(tmp_path):
    root = _repo(tmp_path, flags=ALL_TRUE, tag=False)
    with pytest.raises(CheckpointError) as e:
        require_real_data_ready(root)
    assert "prereg-v1" in str(e.value)


def test_refuses_when_one_flag_false(tmp_path):
    flags = dict(ALL_TRUE, coverage_accepted=False)
    root = _repo(tmp_path, flags=flags, tag=True)
    with pytest.raises(CheckpointError):
        require_real_data_ready(root)


def test_passes_with_all_flags_and_tag(tmp_path):
    root = _repo(tmp_path, flags=ALL_TRUE, tag=True)
    require_real_data_ready(root)  # no exception


def test_create_human_checks_never_overwrites(tmp_path):
    p = tmp_path / "human_checks.yaml"
    create_human_checks(p)
    assert load_checks(p) == DEFAULT_CHECKS
    p.write_text(yaml.safe_dump(dict(DEFAULT_CHECKS, prereg_approved=True)), encoding="utf-8")
    create_human_checks(p)
    assert load_checks(p)["prereg_approved"] is True


def test_require_prereg_sections_names_every_missing_one(tmp_path):
    from src.checkpoints import require_prereg_sections

    root = _repo(tmp_path)
    wanted = ("Addendum E5", "Addendum E6", "Addendum E7")
    (root / "prereg.md").write_text("# prereg\n\n## Addendum E5 (draft)\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "e5")
    _git(root, "tag", "prereg-v1")
    with pytest.raises(CheckpointError) as e:
        require_prereg_sections(root, wanted)
    assert "Addendum E6" in str(e.value) and "Addendum E7" in str(e.value)
    assert "Addendum E5" not in str(e.value)

    # a mention inside another section is not the section
    (root / "prereg.md").write_text("# prereg\n\n## Addendum E5\nsee Addendum E6 and Addendum E7\n", encoding="utf-8")
    _git(root, "commit", "-qam", "mention")
    _git(root, "tag", "-f", "prereg-v1")
    with pytest.raises(CheckpointError, match="Addendum E6, Addendum E7"):
        require_prereg_sections(root, wanted)

    # an edit that is committed but not tagged does not count
    (root / "prereg.md").write_text("# prereg\n\n## Addendum E5\n## Addendum E6\n## Addendum E7\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "all")
    with pytest.raises(CheckpointError):
        require_prereg_sections(root, wanted)

    _git(root, "tag", "-f", "prereg-v1")
    assert require_prereg_sections(root, wanted) is None
