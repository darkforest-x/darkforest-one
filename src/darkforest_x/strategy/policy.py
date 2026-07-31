from __future__ import annotations

from dataclasses import dataclass

from darkforest_x.domain.decision import Decision
from darkforest_x.domain.prediction import Prediction


@dataclass(frozen=True, slots=True)
class FixedPolicy:
    threshold: float
    risk_fraction: float
    stop_atr: float
    target_atr: float
    max_holding_bars: int

    def decide(self, prediction: Prediction) -> Decision:
        accepted = prediction.score >= self.threshold
        return Decision(
            candidate_id=prediction.candidate_id,
            accepted=accepted,
            reason="score_pass" if accepted else "score_below_threshold",
            risk_fraction=self.risk_fraction,
            stop_atr=self.stop_atr,
            target_atr=self.target_atr,
            max_holding_bars=self.max_holding_bars,
        )
