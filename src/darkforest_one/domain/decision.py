from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Decision:
    candidate_id: str
    protocol_version: str
    strategy_version: str
    accepted: bool
    reason: str
    risk_fraction: float
    stop_atr: float
    target_atr: float
    max_holding_bars: int

    def validate(self) -> None:
        if not all((self.candidate_id, self.protocol_version, self.strategy_version, self.reason)):
            raise ValueError("decision identifiers and reason cannot be empty")
        numeric = (self.risk_fraction, self.stop_atr, self.target_atr)
        if not all(isfinite(value) for value in numeric):
            raise ValueError("decision numeric values must be finite")
        if not 0.0 < self.risk_fraction <= 0.01:
            raise ValueError("risk_fraction must be within (0, 0.01]")
        if self.stop_atr <= 0.0:
            raise ValueError("stop_atr must be positive")
        if self.target_atr <= self.stop_atr:
            raise ValueError("target_atr must be greater than stop_atr")
        if self.max_holding_bars <= 0:
            raise ValueError("max_holding_bars must be positive")
