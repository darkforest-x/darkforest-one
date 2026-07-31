from datetime import UTC, datetime, timedelta, timezone

import pytest

from darkforest_one.domain.bar import Bar
from darkforest_one.execution.replay import ReplayStream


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


def test_replay_yields_contiguous_bars_in_order() -> None:
    start = datetime(2026, 7, 31, 6, 0, tzinfo=UTC)
    bars = [bar_at(start), bar_at(start + timedelta(minutes=15))]
    assert list(ReplayStream(bars)) == bars


def test_replay_rejects_gap_by_default() -> None:
    start = datetime(2026, 7, 31, 6, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="gap"):
        list(ReplayStream([bar_at(start), bar_at(start + timedelta(minutes=30))]))
