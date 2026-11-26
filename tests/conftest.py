"""Shared offline fixture: one synthetic market, built once per test session."""

from __future__ import annotations

import pytest

from src.config import load_config
from src.paths import REPO, Paths
from tests.fixtures.make_synthetic import make_synthetic


@pytest.fixture(scope="session")
def fx_cfg():
    return load_config(REPO / "config" / "fixture.yaml")


@pytest.fixture(scope="session")
def fx_raw(tmp_path_factory, fx_cfg):
    root = tmp_path_factory.mktemp("fx")
    make_synthetic(root, seed=fx_cfg.seed)
    return Paths(repo=REPO, root=root, fixture=True)


@pytest.fixture(scope="session")
def fx_built(fx_raw, fx_cfg):
    from src.data.build_panel import build
    from src.data.coverage import build_coverage

    build(fx_cfg, fx_raw, snapshot_id="fixture")
    build_coverage(fx_cfg, fx_raw)
    return fx_raw
