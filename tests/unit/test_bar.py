from datetime import UTC, datetime, timedelta, timezone

import pytest

from darkforest_one.domain.bar import Bar


def make_bar(*, offset: int = 0) -> Bar:
    open_time = datetime(2026, 7, 31, 6, 0, tzinfo=UTC) + timedelta(minutes=15 * offset)
    close_time = open_time + timedelta(minutes=15)
    return Bar(
        symbol="ETH-USDT-SWAP",
        timeframe="15m",
        open_time=open_time,
        close_time=close_time,
        available_time=close_time,
        open=3500.0,
        high=3510.0,
        low=3490.0,
        close=3498.0,
        volume=100.0,
    )


def test_valid_bar() -> None:
    make_bar().validate()


def test_bar_rejects_non_utc_timestamp() -> None:
    bar = make_bar()
    invalid = Bar(
        symbol=bar.symbol,
        timeframe=bar.timeframe,
        open_time=bar.open_time.replace(tzinfo=None),
        close_time=bar.close_time,
        available_time=bar.available_time,
        open=bar.open,
        high=bar.high,
        low=bar.low,
        close=bar.close,
        volume=bar.volume,
    )
    with pytest.raises(ValueError, match="UTC"):
        invalid.validate()


def test_bar_rejects_invalid_ohlc() -> None:
    bar = make_bar()
    invalid = Bar(
        symbol=bar.symbol,
        timeframe=bar.timeframe,
        open_time=bar.open_time,
        close_time=bar.close_time,
        available_time=bar.available_time,
        open=3500.0,
        high=3499.0,
        low=3490.0,
        close=3498.0,
        volume=bar.volume,
    )
    with pytest.raises(ValueError, match="OHLC"):
        invalid.validate()
