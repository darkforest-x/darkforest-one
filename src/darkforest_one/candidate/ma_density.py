from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from math import isfinite

from darkforest_one.domain.candidate import Candidate


def ma_density_candidate_id(
    *,
    protocol_version: str,
    symbol: str,
    timeframe: str,
    signal_time: datetime,
    source_version: str,
) -> str:
    raw_id = "|".join(
        (
            protocol_version,
            symbol,
            timeframe,
            signal_time.isoformat(),
            source_version,
        )
    )
    return sha256(raw_id.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True, slots=True)
class MaDensityDetector:
    bandwidth_atr_max: float
    volatility_percentile_max: float
    protocol_version: str = "df1-eth-15m-short-v1"
    source_version: str = "ma-density-v1"
    timeframe: str = "15m"

    def __post_init__(self) -> None:
        if not isfinite(self.bandwidth_atr_max) or self.bandwidth_atr_max <= 0.0:
            raise ValueError("bandwidth_atr_max must be finite and positive")
        if not isfinite(self.volatility_percentile_max) or not (
            0.0 <= self.volatility_percentile_max <= 1.0
        ):
            raise ValueError("volatility_percentile_max must be within [0, 1]")
        if not all((self.protocol_version, self.source_version, self.timeframe)):
            raise ValueError("detector lineage fields cannot be empty")

    def detect(
        self,
        *,
        symbol: str,
        signal_time: datetime,
        ma_bandwidth_atr: float,
        volatility_percentile: float,
    ) -> Candidate | None:
        if not isfinite(ma_bandwidth_atr) or ma_bandwidth_atr < 0.0:
            raise ValueError("ma_bandwidth_atr must be finite and non-negative")
        if not isfinite(volatility_percentile) or not 0.0 <= volatility_percentile <= 1.0:
            raise ValueError("volatility_percentile must be finite and within [0, 1]")
        if ma_bandwidth_atr > self.bandwidth_atr_max:
            return None
        if volatility_percentile > self.volatility_percentile_max:
            return None

        bandwidth_score = 1.0 - ma_bandwidth_atr / self.bandwidth_atr_max
        if self.volatility_percentile_max == 0.0:
            volatility_score = 1.0
        else:
            volatility_score = 1.0 - volatility_percentile / self.volatility_percentile_max
        confidence = max(0.0, min(1.0, (bandwidth_score + volatility_score) / 2.0))

        candidate = Candidate(
            candidate_id=ma_density_candidate_id(
                protocol_version=self.protocol_version,
                symbol=symbol,
                timeframe=self.timeframe,
                signal_time=signal_time,
                source_version=self.source_version,
            ),
            protocol_version=self.protocol_version,
            symbol=symbol,
            timeframe=self.timeframe,
            signal_time=signal_time,
            side="short",
            source="ma_density_rule",
            source_version=self.source_version,
            confidence=confidence,
        )
        candidate.validate()
        return candidate
