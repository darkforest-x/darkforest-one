from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest

from darkforest_one.data.okx_client import (
    OkxApiError,
    OkxHistoryClient,
    UrllibJsonTransport,
    parse_okx_candle,
)


def candle(ts: datetime, *, confirm: str = "1", close: str = "100.5") -> list[str]:
    return [
        str(int(ts.timestamp() * 1000)),
        "100.0",
        "101.0",
        "99.0",
        close,
        "12.5",
        "0",
        "0",
        confirm,
    ]


class FakeTransport:
    def __init__(self, pages: Mapping[str | None, list[list[str]]]) -> None:
        self.pages = pages
        self.calls: list[dict[str, str]] = []

    def get_json(
        self,
        *,
        url: str,
        params: Mapping[str, str],
        timeout_seconds: float,
    ) -> Mapping[str, Any]:
        assert url.endswith("/api/v5/market/history-candles")
        assert timeout_seconds == 20.0
        copied = dict(params)
        self.calls.append(copied)
        return {"code": "0", "msg": "", "data": self.pages.get(params.get("after"), [])}


def test_parse_okx_candle_ignores_unclosed_row() -> None:
    row = candle(datetime(2026, 8, 1, 0, 0, tzinfo=UTC), confirm="0")
    assert parse_okx_candle(row, symbol="ETH-USDT-SWAP", timeframe="15m") is None


def test_fetch_closed_range_paginates_and_returns_ascending_bars() -> None:
    t0 = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    timestamps = [t0.replace(minute=minute) for minute in (0, 15, 30, 45)]
    t1 = datetime(2026, 8, 1, 1, 0, tzinfo=UTC)
    after_0030 = str(int(timestamps[2].timestamp() * 1000))
    end_cursor = str(int(t1.timestamp() * 1000))
    transport = FakeTransport(
        {
            end_cursor: [candle(timestamps[3]), candle(timestamps[2])],
            after_0030: [candle(timestamps[1]), candle(timestamps[0])],
        }
    )
    client = OkxHistoryClient(transport=transport, sleep=lambda _: None)

    bars = client.fetch_closed_range(start_time=t0, end_time=t1)

    assert [bar.open_time for bar in bars] == timestamps
    assert [call.get("after") for call in transport.calls] == [end_cursor, after_0030]
    assert all(bar.available_time == bar.close_time for bar in bars)


def test_fetch_closed_range_rejects_conflicting_duplicate() -> None:
    t0 = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    end = t0.replace(minute=30)
    transport = FakeTransport(
        {str(int(end.timestamp() * 1000)): [candle(t0), candle(t0, close="100.6")]}
    )
    client = OkxHistoryClient(transport=transport, sleep=lambda _: None)
    with pytest.raises(OkxApiError, match="conflicting duplicate"):
        client.fetch_closed_range(start_time=t0, end_time=end)


def test_parse_okx_candle_rejects_misaligned_timestamp() -> None:
    row = candle(datetime(2026, 8, 1, 0, 0, 1, tzinfo=UTC))
    with pytest.raises(OkxApiError, match="aligned"):
        parse_okx_candle(row, symbol="ETH-USDT-SWAP", timeframe="15m")


def test_fetch_closed_range_rejects_api_error() -> None:
    class ErrorTransport:
        def get_json(
            self,
            *,
            url: str,
            params: Mapping[str, str],
            timeout_seconds: float,
        ) -> Mapping[str, Any]:
            return {"code": "51000", "msg": "invalid request", "data": []}

    client = OkxHistoryClient(transport=ErrorTransport(), sleep=lambda _: None)
    start = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(OkxApiError, match="51000"):
        client.fetch_closed_range(start_time=start, end_time=start.replace(minute=15))


def test_history_client_rejects_request_interval_above_rate_limit() -> None:
    with pytest.raises(ValueError, match="at least 0.1"):
        OkxHistoryClient(transport=FakeTransport({}), request_interval_seconds=0.09)


def test_transport_retries_decode_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    class FakeResponse:
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"code":"0","msg":"","data":[]}'

    def fake_urlopen(request: object, *, timeout: float) -> FakeResponse:
        nonlocal attempts
        attempts += 1
        assert timeout == 1.0
        if attempts == 1:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")
        return FakeResponse()

    sleeps: list[float] = []
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    transport = UrllibJsonTransport(max_retries=1, sleep=sleeps.append)

    payload = transport.get_json(
        url="https://www.okx.com/api/v5/market/history-candles",
        params={"instId": "ETH-USDT-SWAP"},
        timeout_seconds=1.0,
    )

    assert payload["code"] == "0"
    assert attempts == 2
    assert sleeps == [1.0]
