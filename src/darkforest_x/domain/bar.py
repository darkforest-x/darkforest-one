from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite


def _is_aware_utc(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() == timedelta(0)


@dataclass(frozen=True, slots=True)
class Bar:
    symbol: str
    timeframe: str
    open_time: datetime
    close_time: datetime
    available_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def validate(self) -> None:
        if not self.symbol:
            raise ValueError("symbol cannot be empty")
        if not self.timeframe:
            raise ValueError("timeframe cannot be empty")

        times = (self.open_time, self.close_time, self.available_time)
        if not all(_is_aware_utc(timestamp) for timestamp in times):
            raise ValueError("bar timestamps must be timezone-aware UTC")
        if not self.open_time < self.close_time <= self.available_time:
            raise ValueError("expected open_time < close_time <= available_time")

        prices = (self.open, self.high, self.low, self.close)
        if not all(isfinite(price) and price > 0.0 for price in prices):
            raise ValueError("OHLC prices must be finite and positive")
        if self.low > self.high:
            raise ValueError("low cannot exceed high")
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise ValueError("invalid OHLC relationship")
        if not isfinite(self.volume) or self.volume < 0.0:
            raise ValueError("volume must be finite and non-negative")
