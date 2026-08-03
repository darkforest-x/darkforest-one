from __future__ import annotations

from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path

import pytest

from darkforest_one.data.canonical import CanonicalBarStore
from darkforest_one.data.service import update_canonical_bars, validate_canonical_bars
from darkforest_one.domain.bar import Bar
from darkforest_one.governance.config import AppConfig, load_config

requires_pyarrow = pytest.mark.skipif(
    find_spec("pyarrow") is None, reason="pyarrow is unavailable in this runtime"
)


def bar_at(open_time: datetime) -> Bar:
    return Bar(
        symbol="ETH-USDT-SWAP",
        timeframe="15m",
        open_time=open_time,
        close_time=open_time + timedelta(minutes=15),
        available_time=open_time + timedelta(minutes=15),
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=10.0,
    )


class FakeClient:
    def __init__(self, responses: list[tuple[Bar, ...]]) -> None:
        self.responses = responses
        self.starts: list[datetime] = []

    def fetch_closed_range(
        self,
        *,
        start_time: datetime,
        end_time: datetime,
    ) -> tuple[Bar, ...]:
        self.starts.append(start_time)
        return self.responses.pop(0)


@requires_pyarrow
def test_update_is_incremental_and_idempotent(tmp_path: Path) -> None:
    start = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    config = load_config("configs/base.yaml")
    data = config.data.model_copy(
        update={
            "history_start": start,
            "canonical_path": tmp_path / "bars.parquet",
            "manifest_path": tmp_path / "manifest.json",
            "stale_after_bars": 0,
        }
    )
    config = AppConfig.model_validate(config.model_dump() | {"data": data.model_dump()})
    store = CanonicalBarStore(data.canonical_path, data.manifest_path)
    first_two = (bar_at(start), bar_at(start + timedelta(minutes=15)))
    client = FakeClient(
        [
            first_two,
            (first_two[-1],),
            (first_two[-1], bar_at(start + timedelta(minutes=30))),
        ]
    )

    first = update_canonical_bars(
        config=config,
        client=client,
        store=store,
        as_of=start + timedelta(minutes=30),
        source_commit="deadbee",
        created_at=start + timedelta(minutes=30),
    )
    second = update_canonical_bars(
        config=config,
        client=client,
        store=store,
        as_of=start + timedelta(minutes=30),
        source_commit="deadbee",
        created_at=start + timedelta(minutes=30),
    )
    third = update_canonical_bars(
        config=config,
        client=client,
        store=store,
        as_of=start + timedelta(minutes=45),
        source_commit="cafebabe",
        created_at=start + timedelta(minutes=45),
    )

    assert first.changed is True and first.after_count == 2
    assert second.changed is False and second.added_count == 0
    assert second.content_sha256 == first.content_sha256
    assert third.changed is True and third.added_count == 1 and third.after_count == 3
    assert client.starts == [start, start + timedelta(minutes=15), start + timedelta(minutes=15)]
    manifest = validate_canonical_bars(
        config=config,
        store=store,
        as_of=start + timedelta(minutes=45),
    )
    assert manifest.row_count == 3


def test_update_rejects_naive_as_of_before_reading_storage(tmp_path: Path) -> None:
    config = load_config("configs/base.yaml")
    client = FakeClient([])
    store = CanonicalBarStore(tmp_path / "bars.parquet", tmp_path / "manifest.json")

    with pytest.raises(ValueError, match="as_of must be timezone-aware UTC"):
        update_canonical_bars(
            config=config,
            client=client,
            store=store,
            as_of=datetime(2026, 8, 1, 0, 0),
            source_commit="deadbeef",
        )


def test_validate_rejects_naive_as_of_before_reading_storage(tmp_path: Path) -> None:
    config = load_config("configs/base.yaml")
    store = CanonicalBarStore(tmp_path / "bars.parquet", tmp_path / "manifest.json")

    with pytest.raises(ValueError, match="as_of must be timezone-aware UTC"):
        validate_canonical_bars(
            config=config,
            store=store,
            as_of=datetime(2026, 8, 1, 0, 0),
        )
