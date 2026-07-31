from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Prediction:
    candidate_id: str
    model_version: str
    score: float
    expected_net_return: float
