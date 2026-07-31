from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Trade:
    trade_id: str
    candidate_id: str
    model_version: str
    strategy_version: str
    signal_time: datetime
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    fees: float
    slippage: float
    gross_return: float
    net_return: float
    exit_reason: str
