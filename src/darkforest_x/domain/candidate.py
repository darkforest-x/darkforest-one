from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal


@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    symbol: str
    signal_time: datetime
    side: Literal["short"]
    source: str
    source_version: str
    confidence: float

    def validate(self) -> None:
        if self.side != "short":
            raise ValueError("darkforest-x v0.1 is short-only")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
