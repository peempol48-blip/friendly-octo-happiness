"""Filesystem layout (CLAUDE.md §7). Fixture runs live under runs_fixture/ so they never touch real data."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    repo: Path
    root: Path
    fixture: bool

    @property
    def config(self) -> Path:
        return self.repo / "config" / ("fixture.yaml" if self.fixture else "experiment.yaml")

    @property
    def human_checks(self) -> Path:
        return self.repo / "human_checks.yaml"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def snapshots(self) -> Path:
        return self.data / "snapshots"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def ledger(self) -> Path:
        return self.runs / "ledger.csv"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def holdout_dir(self) -> Path:
        return self.root / "holdout"

    @property
    def holdout_panel(self) -> Path:
        return self.holdout_dir / "panel_holdout.parquet"

    @property
    def holdout_lock(self) -> Path:
        return self.holdout_dir / ".lock"

    @property
    def holdout_report(self) -> Path:
        return self.holdout_dir / "report"

    @property
    def forward(self) -> Path:
        return self.root / "forward"

    def snapshot_dir(self, snapshot_id: str) -> Path:
        return self.snapshots / snapshot_id


def get_paths(fixture: bool, repo: Path = REPO) -> Paths:
    if fixture:
        root = Path(os.environ.get("FACTOR_LAB_FIXTURE_ROOT", repo / "runs_fixture"))
    else:
        root = Path(os.environ.get("FACTOR_LAB_REAL_ROOT", repo))
    return Paths(repo=repo, root=root, fixture=fixture)
