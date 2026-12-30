from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Paths(Frozen):
    raw_dir: Path
    normalized_dir: Path
    artifacts_dir: Path


class Universe(Frozen):
    benchmark: Literal["SPY"]
    point_in_time: Literal[True]
    strict_research: bool
    allow_exploratory_subset: bool
    sector_weights: Literal["equal"]


class Fixture(Frozen):
    start: date
    end: date
    securities: Annotated[int, Field(ge=24)]
    min_event_date_groups: Annotated[int, Field(ge=160)]
    sectors: Annotated[int, Field(ge=4)]
    synthetic: Literal[True]


class Event(Frozen):
    timezone: Literal["UTC"]
    calendar: Literal["XNYS"]
    timing: Literal["daily_close"]
    decision_delay_minutes: Literal[15]
    execution_latency_seconds: Literal[60]
    checkpoint_offsets_sessions: tuple[int, ...]
    estimation_window: tuple[int, int]
    min_estimation_pairs: PositiveInt
    descriptive_windows: tuple[tuple[int, int], ...]
    horizons_sessions: tuple[int, ...]
    entry: Literal["next_regular_open"]
    exit: Literal["scheduled_open_h_sessions_later"]


class Splits(Frozen):
    train: tuple[date, date]
    calibration: tuple[date, date]
    holdout: tuple[date, date]
    development_frequency: Literal["quarterly"]
    embargo_sessions: PositiveInt


class Models(Frozen):
    logistic_c: tuple[PositiveFloat, ...]
    ridge_alpha: tuple[PositiveFloat, ...]
    retrieval_k: PositiveInt
    min_comparable_clusters: Annotated[int, Field(ge=30)]
    min_calibration_clusters: Annotated[int, Field(ge=30)]
    ood_similarity_quantile: Annotated[float, Field(gt=0, lt=1)]
    bootstrap_reps: Annotated[int, Field(ge=100)]
    optional_lightgbm: Literal[False]
    optional_nlp: Literal[False]


class Policy(Frozen):
    min_p_net_excess: Annotated[float, Field(ge=0, le=1)]
    require_positive_mean_lower_bound: Literal[True]
    top_k: PositiveInt
    portfolio_horizon_sessions: Literal[1]
    initial_cash: PositiveFloat
    max_position_weight: Annotated[float, Field(gt=0, le=1)]
    max_sector_weight: Annotated[float, Field(gt=0, le=1)]
    one_way_cost_bps: Annotated[float, Field(ge=0, lt=10000)]
    cost_stress_bps: tuple[PositiveFloat, ...]
    allow_fractional: bool
    long_only: Literal[True]
    leverage: Literal[1.0]
    allow_live_orders: Literal[False]


class Validation(Frozen):
    primary: Literal["M6_vs_M2"]
    primary_horizon: Literal[1]
    confidence: Literal[0.95]
    min_independent_groups: Annotated[int, Field(ge=30)]
    seed_random_repeats: PositiveInt


class Config(Frozen):
    version: Literal[3]
    mode: Literal["fixture", "research"]
    seed: int
    paths: Paths
    universe: Universe
    inputs: dict[str, Path | None] | None = None
    fixture: Fixture | None = None
    event: Event
    splits: Splits
    models: Models
    policy: Policy
    validation: Validation

    @model_validator(mode="after")
    def check(self):
        f = self.mode == "fixture"
        if f != (self.fixture is not None) or f == (self.inputs is not None):
            raise ValueError("Separate research inputs from fixtures")
        if not f and (not self.universe.strict_research or self.universe.allow_exploratory_subset):
            raise ValueError("Only strict research supported")
        s = self.splits
        dates = (*s.train, *s.calibration, *s.holdout)
        if sorted(set(dates)) != list(dates):
            raise ValueError("Invalid chronological split")
        e = self.event
        if (
            e.horizons_sessions != (1, 3, 5)
            or e.checkpoint_offsets_sessions != (0, 1, 3)
            or e.estimation_window != (-120, -21)
            or e.min_estimation_pairs > 100
            or any(a > b or a < -20 or b > 20 for a, b in e.descriptive_windows)
        ):
            raise ValueError("Invalid horizon/window")
        if (
            self.policy.max_position_weight > self.policy.max_sector_weight
            or max(self.policy.cost_stress_bps) >= 10000
        ):
            raise ValueError("Inconsistent caps or costs")
        for p in [
            self.paths.artifacts_dir,
            self.paths.normalized_dir,
            self.paths.raw_dir,
            *(self.inputs or {}).values(),
        ]:
            if p is not None and (
                p.is_absolute()
                or ".." in p.parts
                or not p.resolve().is_relative_to(Path.cwd().resolve())
            ):
                raise ValueError("Use isolated project-relative paths")
        if (
            self.paths.artifacts_dir != Path("artifacts") / self.mode
            or self.paths.normalized_dir != Path("data/normalized") / self.mode
        ):
            raise ValueError("Mode-specific paths required")
        if any(p and not p.is_relative_to(Path("data/raw")) for p in (self.inputs or {}).values()):
            raise ValueError("Use data/raw only")
        return self


def load_config(path, mode):
    c = Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf8")))
    if c.mode != mode:
        raise ValueError("Mode mismatch")
    return c
