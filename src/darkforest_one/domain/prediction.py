from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Prediction:
    candidate_id: str
    protocol_version: str
    model_version: str
    score: float
    expected_net_return: float

    def validate(self) -> None:
        if not self.candidate_id or not self.protocol_version or not self.model_version:
            raise ValueError("prediction identifiers cannot be empty")
        if not isfinite(self.score) or not isfinite(self.expected_net_return):
            raise ValueError("prediction values must be finite")
