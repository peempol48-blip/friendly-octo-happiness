"""Human checkpoints (CLAUDE.md §4). Code reads human_checks.yaml; only the human edits it."""

from __future__ import annotations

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
