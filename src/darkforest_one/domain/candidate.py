from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Literal


@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    protocol_version: str
    symbol: str
    timeframe: str
    signal_time: datetime
    side: Literal["short"]
    source: str
    source_version: str
    confidence: float

    def validate(self) -> None:
        required_text = {
            "candidate_id": self.candidate_id,
            "protocol_version": self.protocol_version,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "source": self.source,
            "source_version": self.source_version,
        }
        empty = [name for name, value in required_text.items() if not value]
        if empty:
            raise ValueError(f"candidate fields cannot be empty: {empty}")
        if self.signal_time.tzinfo is None or self.signal_time.utcoffset() != timedelta(0):
            raise ValueError("signal_time must be timezone-aware UTC")
        if self.side != "short":
            raise ValueError("darkforest-one v0.1 is short-only")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and within [0, 1]")
