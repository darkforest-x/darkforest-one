from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Decision:
    candidate_id: str
    accepted: bool
    reason: str
    risk_fraction: float
    stop_atr: float
    target_atr: float
    max_holding_bars: int
