from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from darkforest_one.domain.bar import Bar

OKX_BASE_URL = "https://www.okx.com"
HISTORY_CANDLES_PATH = "/api/v5/market/history-candles"
FIFTEEN_MINUTES = timedelta(minutes=15)
FIFTEEN_MINUTES_MS = 15 * 60 * 1000


class OkxError(RuntimeError):
    """Base error for the public OKX market-data adapter."""


class OkxTransportError(OkxError):
    """Raised when an HTTP response cannot be retrieved or decoded."""


class OkxApiError(OkxError):
    """Raised when OKX returns a non-success response or malformed payload."""


class JsonTransport(Protocol):
    def get_json(
        self,
        *,
        url: str,
        params: Mapping[str, str],
        timeout_seconds: float,
    ) -> Mapping[str, Any]:
        ...


@dataclass(frozen=True, slots=True)
class UrllibJsonTransport:
    max_retries: int = 5
    backoff_base_seconds: float = 1.0
    user_agent: str = (
        "Mozilla/5.0 (compatible; DarkforestOne/0.1; "
        "+https://github.com/darkforest-x/darkforest-one)"
    )
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if self.backoff_base_seconds < 0.0:
            raise ValueError("backoff_base_seconds cannot be negative")

    def get_json(
        self,
        *,
        url: str,
        params: Mapping[str, str],
        timeout_seconds: float,
    ) -> Mapping[str, Any]:
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")

        encoded = urllib.parse.urlencode(params)
        request = urllib.request.Request(
            f"{url}?{encoded}",
            headers={"Accept": "application/json", "User-Agent": self.user_agent},
        )
        attempts = self.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                    decoded = json.loads(response.read().decode("utf-8"))
                if not isinstance(decoded, dict):
                    raise OkxTransportError("OKX response root must be an object")
                return decoded
            except OkxTransportError:
                raise
            except (
                TimeoutError,
                urllib.error.URLError,
                UnicodeDecodeError,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                self.sleep(self.backoff_base_seconds * (2**attempt))

        raise OkxTransportError(f"failed to retrieve OKX market data: {last_error}")


def _require_utc(value: datetime, *, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")


def _parse_timestamp_ms(raw: object) -> int:
    try:
        timestamp_ms = int(str(raw))
    except (TypeError, ValueError) as exc:
        raise OkxApiError("candle timestamp must be an integer in milliseconds") from exc
    if timestamp_ms < 0:
        raise OkxApiError("candle timestamp cannot be negative")
    if timestamp_ms % FIFTEEN_MINUTES_MS != 0:
        raise OkxApiError("15m candle timestamp is not aligned to a 15-minute boundary")
    return timestamp_ms


def parse_okx_candle(
    row: Sequence[object],
    *,
    symbol: str,
    timeframe: str,
) -> Bar | None:
    """Convert one OKX candle array into a validated closed domain bar.

    OKX returns ``[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]``.
    A row with ``confirm=0`` is intentionally ignored because v0.1 accepts only
    closed bars.
    """

    if len(row) < 9:
        raise OkxApiError("candle row must contain at least 9 fields")
    confirm = str(row[8])
    if confirm == "0":
        return None
    if confirm != "1":
        raise OkxApiError(f"unsupported candle confirm value: {confirm!r}")

    timestamp_ms = _parse_timestamp_ms(row[0])
    try:
        open_price = float(str(row[1]))
        high_price = float(str(row[2]))
        low_price = float(str(row[3]))
        close_price = float(str(row[4]))
        volume = float(str(row[5]))
    except (TypeError, ValueError) as exc:
        raise OkxApiError("candle OHLCV fields must be numeric") from exc

    open_time = datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC)
    close_time = open_time + FIFTEEN_MINUTES
    bar = Bar(
        symbol=symbol,
        timeframe=timeframe,
        open_time=open_time,
        close_time=close_time,
        available_time=close_time,
        open=open_price,
        high=high_price,
        low=low_price,
        close=close_price,
        volume=volume,
    )
    try:
        bar.validate()
    except ValueError as exc:
        raise OkxApiError(f"invalid candle at {open_time.isoformat()}: {exc}") from exc
    return bar


@dataclass(slots=True)
class OkxHistoryClient:
    transport: JsonTransport
    instrument: str = "ETH-USDT-SWAP"
    timeframe: str = "15m"
    base_url: str = OKX_BASE_URL
    page_limit: int = 300
    timeout_seconds: float = 20.0
    request_interval_seconds: float = 0.12
    max_pages: int = 10_000
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.instrument != "ETH-USDT-SWAP":
            raise ValueError("v0.1 OKX client is frozen to ETH-USDT-SWAP")
        if self.timeframe != "15m":
            raise ValueError("v0.1 OKX client is frozen to 15m")
        if not 1 <= self.page_limit <= 300:
            raise ValueError("page_limit must be within [1, 300]")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if self.request_interval_seconds < 0.1:
            raise ValueError("request_interval_seconds must be at least 0.1")
        if self.max_pages <= 0:
            raise ValueError("max_pages must be positive")

    def _fetch_page(self, *, after_ms: int | None) -> Sequence[object]:
        params = {
            "instId": self.instrument,
            "bar": self.timeframe,
            "limit": str(self.page_limit),
        }
        if after_ms is not None:
            params["after"] = str(after_ms)
        payload = self.transport.get_json(
            url=f"{self.base_url}{HISTORY_CANDLES_PATH}",
            params=params,
            timeout_seconds=self.timeout_seconds,
        )
        if str(payload.get("code")) != "0":
            raise OkxApiError(
                f"OKX API error code={payload.get('code')!r} msg={payload.get('msg')!r}"
            )
        data = payload.get("data")
        if not isinstance(data, list):
            raise OkxApiError("OKX response data must be a list")
        return data

    def fetch_closed_range(
        self,
        *,
        start_time: datetime,
        end_time: datetime,
    ) -> tuple[Bar, ...]:
        """Fetch confirmed candles in ``[start_time, end_time]``.

        ``start_time`` is the earliest permitted candle open. ``end_time`` is an
        as-of timestamp; a candle is retained only when its close is not later
        than this value. Pages are requested newest-first and returned in strict
        chronological order.
        """

        _require_utc(start_time, name="start_time")
        _require_utc(end_time, name="end_time")
        if start_time >= end_time:
            raise ValueError("start_time must be earlier than end_time")
        start_ms = int(start_time.timestamp() * 1000)
        if start_ms % FIFTEEN_MINUTES_MS != 0:
            raise ValueError("start_time must align to a 15-minute boundary")

        bars_by_open_time: dict[datetime, Bar] = {}
        after_ms: int | None = int(end_time.timestamp() * 1000)
        seen_cursors: set[int] = set()

        for page_number in range(self.max_pages):
            if page_number > 0:
                self.sleep(self.request_interval_seconds)
            page = self._fetch_page(after_ms=after_ms)
            if not page:
                break

            raw_timestamps: list[int] = []
            for raw_row in page:
                if not isinstance(raw_row, list):
                    raise OkxApiError("each OKX candle must be a list")
                timestamp_ms = _parse_timestamp_ms(raw_row[0] if raw_row else None)
                raw_timestamps.append(timestamp_ms)
                bar = parse_okx_candle(
                    raw_row,
                    symbol=self.instrument,
                    timeframe=self.timeframe,
                )
                if bar is None:
                    continue
                if bar.open_time < start_time or bar.close_time > end_time:
                    continue
                existing = bars_by_open_time.get(bar.open_time)
                if existing is not None and existing != bar:
                    raise OkxApiError(
                        f"conflicting duplicate candle at {bar.open_time.isoformat()}"
                    )
                bars_by_open_time[bar.open_time] = bar

            if not raw_timestamps:
                break
            oldest_ms = min(raw_timestamps)
            if oldest_ms <= start_ms:
                break
            if oldest_ms in seen_cursors:
                raise OkxApiError("OKX pagination cursor did not make progress")
            seen_cursors.add(oldest_ms)
            after_ms = oldest_ms
        else:
            raise OkxApiError("OKX pagination exceeded max_pages")

        return tuple(bars_by_open_time[key] for key in sorted(bars_by_open_time))
