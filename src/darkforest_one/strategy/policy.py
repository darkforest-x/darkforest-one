from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from darkforest_one.domain.decision import Decision
from darkforest_one.domain.prediction import Prediction


@dataclass(frozen=True, slots=True)
class FixedPolicy:
    protocol_version: str
    strategy_version: str
    threshold: float
    risk_fraction: float
    stop_atr: float
    target_atr: float
    max_holding_bars: int

    def __post_init__(self) -> None:
        if not all((self.protocol_version, self.strategy_version)):
            raise ValueError("policy lineage fields cannot be empty")
        if not isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        if not isfinite(self.risk_fraction) or not 0.0 < self.risk_fraction <= 0.01:
            raise ValueError("risk_fraction must be within (0, 0.01]")
        if not isfinite(self.stop_atr) or self.stop_atr <= 0.0:
            raise ValueError("stop_atr must be finite and positive")
        if not isfinite(self.target_atr) or self.target_atr <= self.stop_atr:
            raise ValueError("target_atr must be finite and greater than stop_atr")
        if self.max_holding_bars <= 0:
            raise ValueError("max_holding_bars must be positive")

    def decide(self, prediction: Prediction) -> Decision:
        prediction.validate()
        if prediction.protocol_version != self.protocol_version:
            raise ValueError("prediction protocol does not match policy protocol")
        accepted = prediction.score >= self.threshold
        decision = Decision(
            candidate_id=prediction.candidate_id,
            protocol_version=self.protocol_version,
            strategy_version=self.strategy_version,
            accepted=accepted,
            reason="score_pass" if accepted else "score_below_threshold",
            risk_fraction=self.risk_fraction,
            stop_atr=self.stop_atr,
            target_atr=self.target_atr,
            max_holding_bars=self.max_holding_bars,
        )
        decision.validate()
        return decision
