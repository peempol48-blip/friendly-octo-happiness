"""Human checkpoints (CLAUDE.md §4). Code reads human_checks.yaml; only the human edits it."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

DEFAULT_CHECKS = {
    "prereg_approved": False,
    "ticker_map_confirmed": False,
    "coverage_accepted": False,
    "hand_trace_verified": False,
    "agent_real_allowed": False,
}
_COMMENTS = {
    "prereg_approved": "M0: CONFIRM items in §2 checked against the Master Spec",
    "ticker_map_confirmed": "M1: data/ticker_map_candidates.csv reviewed",
    "coverage_accepted": "M1: coverage report read; limitations accepted",
    "hand_trace_verified": "M2: 3 stocks recomputed by hand (non-blocking)",
    "agent_real_allowed": "M4: allow a real LLM call (otherwise MockAgent)",
}
REQUIRED_FOR_REAL = ("prereg_approved", "ticker_map_confirmed", "coverage_accepted")
PREREG_TAG = "prereg-v1"


class CheckpointError(Exception):
    pass


def create_human_checks(path) -> bool:
    """Create the file once. Never overwrites. Returns True if created."""
    path = Path(path)
    if path.exists():
        return False
    lines = [f"{k}: false{' ' * max(1, 22 - len(k))}# {_COMMENTS[k]}" for k in DEFAULT_CHECKS]
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return True


def load_checks(path) -> dict:
    path = Path(path)
    if not path.exists():
        return dict(DEFAULT_CHECKS)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = dict(DEFAULT_CHECKS)
    for k in DEFAULT_CHECKS:
        if k in data:
            out[k] = data[k] is True
    return out


def git_tag_exists(root, tag: str) -> bool:
    try:
        r = subprocess.run(["git", "tag", "--list", tag], cwd=root, capture_output=True, text=True,
                           check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    return r.stdout.strip() == tag


def require_real_data_ready(root) -> None:
    """Real-data backtest/gates/agent refuse unless the three checks hold and tag prereg-v1 exists."""
    root = Path(root)
    checks = load_checks(root / "human_checks.yaml")
    problems = [f"{k} is not true in human_checks.yaml" for k in REQUIRED_FOR_REAL if not checks[k]]
    if not git_tag_exists(root, PREREG_TAG):
        problems.append(f"git tag {PREREG_TAG} does not exist")
    if problems:
        raise CheckpointError("real-data command refused:\n  - " + "\n  - ".join(problems))


def _has_section(text: str, section: str) -> bool:
    """`section` starts a heading (a mention in running text is not the section)."""
    return re.search(rf"^#+\s+{re.escape(section)}\b", text, re.MULTILINE) is not None


def require_prereg_section(root, section: str, tag: str = PREREG_TAG) -> None:
    """E5: real-data mining refuses unless prereg.md *as tagged* contains `section` (the human approves an
    addendum by committing it and re-tagging prereg-v1; an untagged edit does not count)."""
    try:
        r = subprocess.run(["git", "show", f"{tag}:prereg.md"], cwd=Path(root), capture_output=True,
                           text=True, encoding="utf-8", check=False)
    except FileNotFoundError as e:
        raise CheckpointError(f"git is not available: {e}") from e
    if r.returncode != 0:
        raise CheckpointError(f"real-data mining refused: prereg.md not found at git tag {tag}")
    if not _has_section(r.stdout, section):
        raise CheckpointError(f"real-data mining refused: prereg.md at tag {tag} has no '{section}' section. "
                              f"The human must approve the addendum in prereg.md and re-tag {tag}.")


def require_prereg_sections(root, sections: tuple[str, ...], tag: str = PREREG_TAG) -> None:
    """Refuse unless prereg.md as tagged contains every named section; the error names all missing ones."""
    try:
        r = subprocess.run(["git", "show", f"{tag}:prereg.md"], cwd=Path(root), capture_output=True,
                           text=True, encoding="utf-8", check=False)
    except FileNotFoundError as e:
        raise CheckpointError(f"git is not available: {e}") from e
    if r.returncode != 0:
        raise CheckpointError(f"real-data command refused: prereg.md not found at git tag {tag}")
    missing = [s for s in sections if not _has_section(r.stdout, s)]
    if missing:
        raise CheckpointError(f"real-data command refused: prereg.md at tag {tag} lacks: {', '.join(missing)}. "
                              f"The human must approve the addendum in prereg.md and re-tag {tag}.")
