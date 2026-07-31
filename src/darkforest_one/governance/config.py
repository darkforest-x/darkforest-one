from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REQUIRED_PROTOCOL = "df1-eth-15m-short-v1"
REQUIRED_MARKET = {
    "exchange": "okx",
    "symbol": "ETH-USDT-SWAP",
    "timeframe": "15m",
    "side": "short",
}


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


class CandidateConfig(StrictModel):
    type: Literal["ma_density"]
    version: Literal["ma-density-v1"]
    bandwidth_atr_max: float = Field(gt=0.0)
    volatility_percentile_max: float = Field(ge=0.0, le=1.0)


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
    candidate: CandidateConfig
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
