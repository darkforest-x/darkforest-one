from datetime import UTC, datetime, timedelta

import pytest

from darkforest_one.data.validator import validate_bar_sequence, validate_closed_tail
from darkforest_one.domain.bar import Bar


def bar_at(open_time: datetime) -> Bar:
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
        close=3501.0,
        volume=100.0,
    )


def test_validate_contiguous_sequence() -> None:
    start = datetime(2026, 7, 31, 6, 0, tzinfo=UTC)
    summary = validate_bar_sequence([bar_at(start), bar_at(start + timedelta(minutes=15))])
    assert summary.count == 2
    assert summary.symbol == "ETH-USDT-SWAP"


def test_validate_sequence_rejects_gap() -> None:
    start = datetime(2026, 7, 31, 6, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="gap or overlap"):
        validate_bar_sequence([bar_at(start), bar_at(start + timedelta(minutes=30))])


def test_validate_closed_tail_rejects_unclosed_bar() -> None:
    start = datetime(2026, 7, 31, 6, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="unclosed"):
        validate_closed_tail(
            [bar_at(start)],
            as_of=start + timedelta(minutes=10),
            stale_after_bars=0,
        )


def test_validate_closed_tail_rejects_stale_tail() -> None:
    start = datetime(2026, 7, 31, 6, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="stale by 2 bars"):
        validate_closed_tail(
            [bar_at(start)],
            as_of=start + timedelta(minutes=45),
            stale_after_bars=1,
        )
