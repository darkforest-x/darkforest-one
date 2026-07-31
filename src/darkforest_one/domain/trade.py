from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite


@dataclass(frozen=True, slots=True)
class Trade:
    trade_id: str
    candidate_id: str
    protocol_version: str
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

    def validate(self) -> None:
        identifiers = (
            self.trade_id,
            self.candidate_id,
            self.protocol_version,
            self.model_version,
            self.strategy_version,
            self.exit_reason,
        )
        if not all(identifiers):
            raise ValueError("trade identifiers and exit_reason cannot be empty")
        timestamps = (self.signal_time, self.entry_time, self.exit_time)
        if not all(ts.tzinfo is not None and ts.utcoffset() == timedelta(0) for ts in timestamps):
            raise ValueError("trade timestamps must be timezone-aware UTC")
        if not self.signal_time <= self.entry_time <= self.exit_time:
            raise ValueError("expected signal_time <= entry_time <= exit_time")
        prices = (self.entry_price, self.exit_price)
        if not all(isfinite(price) and price > 0.0 for price in prices):
            raise ValueError("trade prices must be finite and positive")
        economics = (self.fees, self.slippage, self.gross_return, self.net_return)
        if not all(isfinite(value) for value in economics):
            raise ValueError("trade economics must be finite")
        if self.fees < 0.0 or self.slippage < 0.0:
            raise ValueError("fees and slippage cannot be negative")
