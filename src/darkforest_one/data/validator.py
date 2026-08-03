from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from darkforest_one.domain.bar import Bar


@dataclass(frozen=True, slots=True)
class BarSequenceSummary:
    count: int
    symbol: str
    timeframe: str
    start_time: datetime
    end_time: datetime


def validate_bar_sequence(
    bars: Iterable[Bar],
    *,
    expected_interval: timedelta = timedelta(minutes=15),
) -> BarSequenceSummary:
    if expected_interval <= timedelta(0):
        raise ValueError("expected_interval must be positive")

    materialized = tuple(bars)
    if not materialized:
        raise ValueError("bar sequence cannot be empty")

    first = materialized[0]
    first.validate()
    symbol = first.symbol
    timeframe = first.timeframe
    previous = first
    seen_open_times = {first.open_time}

    if first.close_time - first.open_time != expected_interval:
        raise ValueError("bar interval does not match expected_interval")

    for current in materialized[1:]:
        current.validate()
        if current.symbol != symbol or current.timeframe != timeframe:
            raise ValueError("bar sequence must contain one symbol and timeframe")
        if current.open_time in seen_open_times:
            raise ValueError("duplicate bar open_time")
        if current.close_time - current.open_time != expected_interval:
            raise ValueError("bar interval does not match expected_interval")
        if current.open_time != previous.close_time:
            raise ValueError("bar sequence contains a gap or overlap")
        seen_open_times.add(current.open_time)
        previous = current

    return BarSequenceSummary(
        count=len(materialized),
        symbol=symbol,
        timeframe=timeframe,
        start_time=first.open_time,
        end_time=materialized[-1].close_time,
    )


def latest_closed_boundary(*, as_of: datetime, interval: timedelta) -> datetime:
    if as_of.tzinfo is None or as_of.utcoffset() != timedelta(0):
        raise ValueError("as_of must be timezone-aware UTC")
    if interval <= timedelta(0):
        raise ValueError("interval must be positive")
    interval_seconds = int(interval.total_seconds())
    if interval_seconds <= 0 or interval.total_seconds() != interval_seconds:
        raise ValueError("interval must contain a whole positive number of seconds")
    epoch_seconds = int(as_of.timestamp())
    boundary_seconds = epoch_seconds - (epoch_seconds % interval_seconds)
    return datetime.fromtimestamp(boundary_seconds, tz=UTC)


def validate_closed_tail(
    bars: Iterable[Bar],
    *,
    as_of: datetime,
    expected_interval: timedelta = timedelta(minutes=15),
    stale_after_bars: int = 2,
) -> None:
    if stale_after_bars < 0:
        raise ValueError("stale_after_bars cannot be negative")
    materialized = tuple(bars)
    validate_bar_sequence(materialized, expected_interval=expected_interval)
    latest = materialized[-1]
    if any(bar.close_time > as_of or bar.available_time > as_of for bar in materialized):
        raise ValueError("bar sequence contains an unclosed or unavailable bar")

    expected_close = latest_closed_boundary(as_of=as_of, interval=expected_interval)
    lag = expected_close - latest.close_time
    if lag < timedelta(0):
        raise ValueError("bar tail extends beyond the latest closed boundary")
    if lag > expected_interval * stale_after_bars:
        lag_bars = int(lag / expected_interval)
        raise ValueError(f"bar tail is stale by {lag_bars} bars")
