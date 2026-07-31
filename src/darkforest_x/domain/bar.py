from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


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
        times = (self.open_time, self.close_time, self.available_time)
        if any(t.tzinfo is None or t.utcoffset() is None for t in times):
            raise ValueError("bar timestamps must be timezone-aware")
        if any(t.astimezone(timezone.utc).utcoffset() != timezone.utc.utcoffset(t) for t in times):
            raise ValueError("bar timestamps must use UTC")
        if not self.open_time < self.close_time <= self.available_time:
            raise ValueError("expected open_time < close_time <= available_time")
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise ValueError("invalid OHLC relationship")
        if self.low > self.high:
            raise ValueError("low cannot exceed high")
        if self.volume < 0:
            raise ValueError("volume cannot be negative")
