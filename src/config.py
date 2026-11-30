"""Config loading (pydantic, unknown keys are errors) and config hashing (CLAUDE.md §8)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator


class ConfigError(Exception):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class YFinanceCfg(_Strict):
    auto_adjust: bool
    repair: bool
    batch_size: int
    sleep_s: float
    max_retries: int


class HaircutCfg(_Strict):
    base: float
    stress: float


class DataCfg(_Strict):
    snapshot_id: str | None
    constituents_repo: str
    price_start: date
    index_start: date
    yfinance: YFinanceCfg
    coverage_warn: float
    delist_haircut: HaircutCfg
    ticker_reuse_gap_days: int
    end_of_data_pending_days: int


class UniverseCfg(_Strict):
    start: date
    min_eligible: int


class PeriodsCfg(_Strict):
    warmup: tuple[date, date]
    train: tuple[date, date]
    validation: tuple[date, date]
    holdout: tuple[date, date | Literal["snapshot_end"]]


class MomentumCfg(_Strict):
    lookback: int
    skip: int
    min_obs: int


class LowVolCfg(_Strict):
    window: int
    min_obs: int


class FactorsCfg(_Strict):
    momentum: MomentumCfg
    low_vol: LowVolCfg


class MarketStateCfg(_Strict):
    trend_sma: int
    vol_window: int
    stress_lookback: int
    stress_pct: float


class FactorStrengthCfg(_Strict):
    active_window: int


class ActiveDownsideCfg(_Strict):
    window: int
    history_min_days: int


class MarketOnlyCfg(_Strict):
    up_calm: float
    up_stress: float
    down_calm: float
    down_stress: float


class FactorOnlyCfg(_Strict):
    mom_stronger: float
    lv_stronger: float
    neutral: float


class WeightsCfg(_Strict):
    static: float
    market_only: MarketOnlyCfg
    factor_only: FactorOnlyCfg
    both: Literal["mean"]
    static_matched: bool


class ExecutionCfg(_Strict):
    rebalance: Literal["month_end"]
    cash_rate: Literal["DTB3"]


class BreakEvenCfg(_Strict):
    lo: float
    hi: float
    tol: float


class CostsCfg(_Strict):
    base: float
    sensitivity: tuple[float, ...]
    break_even: BreakEvenCfg


class BootstrapCfg(_Strict):
    block_months: int
    n: int


class SubperiodsCfg(_Strict):
    train: tuple[tuple[date, date], ...]
    validation: tuple[tuple[date, date], ...]


class EvaluationCfg(_Strict):
    nw_lag: int
    bootstrap: BootstrapCfg
    subperiods: SubperiodsCfg


class GatesCfg(_Strict):
    t_known: float
    t_new: float
    p_timing: float
    p_state: float
    state_min_months: int
    state_min_episodes: int
    dsr_min: float
    accounting_tol: float
    weight_sum_tol: float


class DemoDefaultCfg(_Strict):
    type: str
    params: dict[str, float]


class AgentCfg(_Strict):
    provider: Literal["mock", "anthropic", "openai"]
    model: str
    reviewer_model: str
    openai_model: str
    openai_reviewer_model: str
    max_usd_per_call: float
    budget_per_session: int
    allowed_period: Literal["validation"]
    registry: dict[str, tuple[float, ...]]
    demo_default: DemoDefaultCfg


class MiningCfg(_Strict):
    rounds: int
    per_round: int
    max_candidates: int
    max_usd_per_session: float
    shortlist_max: int
    max_corr: float
    min_coverage: float
    max_len: int
    max_depth: int
    max_window: int
    max_consts: int
    causality_checks: int
    mock_expressions: tuple[str, ...]


class ResearchCfg(_Strict):
    rounds: int
    families: tuple[str, ...]
    family_rest_after: int
    exit_coverage_min: float
    wf_min_selection_years: int
    placebo_permutations: int
    random_formulas: int


class Config(_Strict):
    version: int
    seed: int
    data: DataCfg
    universe: UniverseCfg
    periods: PeriodsCfg
    factors: FactorsCfg
    market_state: MarketStateCfg
    factor_strength: FactorStrengthCfg
    active_downside: ActiveDownsideCfg
    weights_mom: WeightsCfg
    execution: ExecutionCfg
    costs_bps: CostsCfg
    evaluation: EvaluationCfg
    gates: GatesCfg
    agent: AgentCfg
    mining: MiningCfg
    research: ResearchCfg

    @field_validator("version")
    @classmethod
    def _v3(cls, v: int) -> int:
        if v != 3:
            raise ValueError("config version must be 3")
        return v

    # ---- derived helpers -------------------------------------------------
    @property
    def holdout_start(self) -> pd.Timestamp:
        return pd.Timestamp(self.periods.holdout[0])

    @property
    def dev_end(self) -> pd.Timestamp:
        """Last calendar day that belongs to the development data (day before holdout)."""
        return self.holdout_start - pd.Timedelta(days=1)

    def period_bounds(self, name: str, data_end=None) -> tuple[pd.Timestamp, pd.Timestamp]:
        if name not in ("warmup", "train", "validation", "holdout"):
            raise ConfigError(f"unknown period {name!r}")
        start, end = getattr(self.periods, name)
        if end == "snapshot_end":
            if data_end is None:
                raise ConfigError("holdout end is snapshot_end; pass data_end")
            end = data_end
        return pd.Timestamp(start), pd.Timestamp(end)

    def costs_all(self) -> list[float]:
        return [float(self.costs_bps.base), *[float(c) for c in self.costs_bps.sensitivity]]


def load_config(path) -> Config:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"config {path} is not a mapping")
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"invalid config {path}:\n{e}") from e


def canonical_json(cfg: Config) -> str:
    return json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def config_hash(cfg: Config) -> str:
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()
