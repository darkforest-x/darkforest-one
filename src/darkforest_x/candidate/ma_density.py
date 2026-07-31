from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

from darkforest_x.domain.candidate import Candidate


@dataclass(frozen=True, slots=True)
class MaDensityDetector:
    bandwidth_atr_max: float
    source_version: str = "ma-density-v1"

    def detect(
        self,
        *,
        symbol: str,
        signal_time: datetime,
        ma_bandwidth_atr: float,
    ) -> Candidate | None:
        if ma_bandwidth_atr < 0:
            raise ValueError("ma_bandwidth_atr cannot be negative")
        if ma_bandwidth_atr > self.bandwidth_atr_max:
            return None
        confidence = max(0.0, min(1.0, 1.0 - ma_bandwidth_atr / self.bandwidth_atr_max))
        raw_id = f"{symbol}|{signal_time.isoformat()}|{self.source_version}"
        candidate = Candidate(
            candidate_id=sha256(raw_id.encode("utf-8")).hexdigest()[:24],
            symbol=symbol,
            signal_time=signal_time,
            side="short",
            source="ma_density_rule",
            source_version=self.source_version,
            confidence=confidence,
        )
        candidate.validate()
        return candidate
