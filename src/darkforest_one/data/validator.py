from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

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
