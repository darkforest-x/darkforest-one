from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REQUIRED_PROTOCOL = "df1-eth-15m-short-v1"
REQUIRED_MARKET = {
    "exchange": "okx",
    "symbol": "ETH-USDT-SWAP",
    "timeframe": "15m",
    "side": "short",
}
JUDGMENT_ARTIFACT_DIRECTORY = Path("data/research/judgment/lgbm-net-return-v1")
JUDGMENT_MODEL_DIRECTORY = Path("models/registry")
FROZEN_HOLDOUT_START = datetime(2026, 5, 4, tzinfo=UTC)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectConfig(StrictModel):
    name: Literal["darkforest-one"]
    protocol_version: Literal["df1-eth-15m-short-v1"]


class MarketConfig(StrictModel):
    exchange: Literal["okx"]
    symbol: Literal["ETH-USDT-SWAP"]
    timeframe: Literal["15m"]
    side: Literal["short"]


class DataConfig(StrictModel):
    history_start: datetime
    canonical_path: Path
    manifest_path: Path
    request_limit: int = Field(ge=1, le=300)
    timeout_seconds: float = Field(gt=0.0, le=60.0)
    max_retries: int = Field(ge=0, le=10)
    request_interval_seconds: float = Field(ge=0.1)
    stale_after_bars: int = Field(ge=0, le=8)

    @field_validator("history_start")
    @classmethod
    def validate_history_start(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("history_start must be timezone-aware UTC")
        if value.minute % 15 != 0 or any((value.second, value.microsecond)):
            raise ValueError("history_start must align to a 15-minute boundary")
        return value

    @model_validator(mode="after")
    def validate_paths(self) -> Self:
        if self.canonical_path == self.manifest_path:
            raise ValueError("canonical_path and manifest_path must be different")
        if self.canonical_path.suffix != ".parquet":
            raise ValueError("canonical_path must end in .parquet")
        if self.manifest_path.suffix != ".json":
            raise ValueError("manifest_path must end in .json")
        return self


class CandidateConfig(StrictModel):
    type: Literal["ma_density"]
    version: Literal["ma-density-v1"]
    bandwidth_atr_max: float = Field(gt=0.0)
    volatility_percentile_max: float = Field(ge=0.0, le=1.0)
    volatility_lookback_bars: int = Field(ge=2)
    volatility_min_periods: int = Field(ge=2)
    volatility_buckets: int = Field(ge=2, le=20)
    matcher_version: Literal["volatility-bucket-random-v1"]
    controls_per_candidate: Literal[1]
    control_seed: str = Field(min_length=1, max_length=128)
    dataset_path: Path
    diagnostics_path: Path
    manifest_path: Path

    @model_validator(mode="after")
    def validate_candidate_artifacts(self) -> Self:
        if self.volatility_min_periods > self.volatility_lookback_bars:
            raise ValueError("volatility_min_periods cannot exceed volatility_lookback_bars")
        paths = (self.dataset_path, self.diagnostics_path, self.manifest_path)
        if len(set(paths)) != len(paths):
            raise ValueError("candidate artifact paths must be different")
        if self.dataset_path.suffix != ".parquet":
            raise ValueError("candidate dataset_path must end in .parquet")
        if self.diagnostics_path.suffix != ".json":
            raise ValueError("candidate diagnostics_path must end in .json")
        if self.manifest_path.suffix != ".json":
            raise ValueError("candidate manifest_path must end in .json")
        return self


class JudgmentConfig(StrictModel):
    label_version: Literal["fixed-next-bar-open-v1"]
    model_version: Literal["lgbm-net-return-v1"]
    development_cutoff: datetime
    feature_columns: tuple[
        Literal["ma_bandwidth_atr"],
        Literal["volatility_percentile"],
        Literal["normalized_atr14"],
        Literal["price_distance_to_ma_center"],
        Literal["candidate_confidence"],
    ]
    labels_path: Path
    predictions_path: Path
    metrics_path: Path
    manifest_path: Path
    model_path: Path
    min_train_samples: int = Field(ge=1)
    calibration_samples: int = Field(ge=1)
    test_samples: int = Field(ge=1)
    step_samples: int = Field(ge=1)
    random_seed: int = Field(ge=0, le=4_294_967_295)
    n_estimators: int = Field(ge=1, le=100_000)
    learning_rate: float = Field(gt=0.0, le=1.0)
    num_leaves: int = Field(ge=2, le=131_072)
    max_depth: int = Field(ge=1, le=31)
    min_child_samples: int = Field(ge=1)
    early_stopping_rounds: int = Field(ge=1)

    @field_validator("development_cutoff")
    @classmethod
    def validate_development_cutoff(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("development_cutoff must be timezone-aware UTC")
        if value.minute % 15 != 0 or any((value.second, value.microsecond)):
            raise ValueError("development_cutoff must align to a 15-minute boundary")
        if value > FROZEN_HOLDOUT_START:
            raise ValueError("development_cutoff cannot move beyond the frozen holdout start")
        return value

    @model_validator(mode="after")
    def validate_judgment_contract(self) -> Self:
        artifact_paths = (
            self.labels_path,
            self.predictions_path,
            self.metrics_path,
            self.manifest_path,
            self.model_path,
        )
        if len(set(artifact_paths)) != len(artifact_paths):
            raise ValueError("judgment artifact paths must be different")

        research_paths = (
            self.labels_path,
            self.predictions_path,
            self.metrics_path,
            self.manifest_path,
        )
        if any(path.parent != JUDGMENT_ARTIFACT_DIRECTORY for path in research_paths):
            raise ValueError("judgment artifacts must stay in the versioned judgment directory")
        if self.model_path.parent != JUDGMENT_MODEL_DIRECTORY:
            raise ValueError("model_path must stay in models/registry")

        if self.labels_path.suffix != ".parquet":
            raise ValueError("judgment labels_path must end in .parquet")
        if self.predictions_path.suffix != ".parquet":
            raise ValueError("judgment predictions_path must end in .parquet")
        if self.metrics_path.suffix != ".json":
            raise ValueError("judgment metrics_path must end in .json")
        if self.manifest_path.suffix != ".json":
            raise ValueError("judgment manifest_path must end in .json")
        if self.model_path.suffix != ".txt":
            raise ValueError("judgment model_path must end in .txt")

        if self.early_stopping_rounds >= self.n_estimators:
            raise ValueError("early_stopping_rounds must be less than n_estimators")
        if self.num_leaves > 2**self.max_depth:
            raise ValueError("num_leaves cannot exceed the capacity of max_depth")
        if self.step_samples < self.test_samples:
            raise ValueError("step_samples cannot be less than test_samples")
        return self


class StrategyConfig(StrictModel):
    version: Literal["fixed-policy-v1"]
    entry: Literal["next_bar_open"]
    threshold: float
    stop_atr: float = Field(gt=0.0)
    target_atr: float = Field(gt=0.0)
    max_holding_bars: int = Field(gt=0)
    risk_fraction: float = Field(gt=0.0, le=0.01)
    max_positions: Literal[1]

    @model_validator(mode="after")
    def validate_target(self) -> Self:
        if self.target_atr <= self.stop_atr:
            raise ValueError("target_atr must be greater than stop_atr")
        return self


class CostConfig(StrictModel):
    fee_bps_round_trip: float = Field(ge=0.0)
    slippage_bps_round_trip: float = Field(ge=0.0)


class SafetyConfig(StrictModel):
    live_orders_enabled: Literal[False]


class AppConfig(StrictModel):
    project: ProjectConfig
    market: MarketConfig
    data: DataConfig
    candidate: CandidateConfig
    judgment: JudgmentConfig
    strategy: StrategyConfig
    costs: CostConfig
    safety: SafetyConfig

    @property
    def protocol_version(self) -> str:
        return self.project.protocol_version

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def data_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "protocol_version": self.protocol_version,
                "market": self.market.model_dump(mode="json"),
                "data": self.data.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def candidate_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "protocol_version": self.protocol_version,
                "market": self.market.model_dump(mode="json"),
                "candidate": self.candidate.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def judgment_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "protocol_version": self.protocol_version,
                "market": self.market.model_dump(mode="json"),
                "judgment": self.judgment.model_dump(mode="json"),
                "strategy": self.strategy.model_dump(mode="json"),
                "costs": self.costs.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(payload.encode("utf-8")).hexdigest()


def validate_config(config: AppConfig) -> None:
    if config.protocol_version != REQUIRED_PROTOCOL:
        raise ValueError("unsupported protocol_version")
    if config.market.model_dump() != REQUIRED_MARKET:
        raise ValueError("v0.1 market scope is immutable")
    if config.safety.live_orders_enabled is not False:
        raise ValueError("live orders must remain disabled in v0.1")
    if config.strategy.max_positions != 1:
        raise ValueError("v0.1 supports exactly one concurrent position")
    if config.strategy.target_atr <= config.strategy.stop_atr:
        raise ValueError("target_atr must be greater than stop_atr")
    if config.judgment.development_cutoff > FROZEN_HOLDOUT_START:
        raise ValueError("development_cutoff cannot move beyond the frozen holdout start")
    data_paths = {config.data.canonical_path, config.data.manifest_path}
    candidate_paths = {
        config.candidate.dataset_path,
        config.candidate.diagnostics_path,
        config.candidate.manifest_path,
    }
    if data_paths & candidate_paths:
        raise ValueError("candidate artifacts cannot overwrite canonical data artifacts")
    judgment_paths = {
        config.judgment.labels_path,
        config.judgment.predictions_path,
        config.judgment.metrics_path,
        config.judgment.manifest_path,
        config.judgment.model_path,
    }
    if (data_paths | candidate_paths) & judgment_paths:
        raise ValueError("judgment artifacts cannot overwrite upstream artifacts")


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    config = AppConfig.model_validate(raw)
    validate_config(config)
    return config
