from __future__ import annotations

from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path

import pytest

from darkforest_one.data.canonical import (
    CanonicalBarManifest,
    CanonicalBarStore,
    bars_to_frame,
    canonical_content_sha256,
    frame_to_bars,
    merge_bars,
)
from darkforest_one.domain.bar import Bar

requires_pyarrow = pytest.mark.skipif(
    find_spec("pyarrow") is None, reason="pyarrow is unavailable in this runtime"
)


def bar_at(open_time: datetime, *, close: float = 100.0) -> Bar:
    return Bar(
        symbol="ETH-USDT-SWAP",
        timeframe="15m",
        open_time=open_time,
        close_time=open_time + timedelta(minutes=15),
        available_time=open_time + timedelta(minutes=15),
        open=100.0,
        high=max(101.0, close),
        low=min(99.0, close),
        close=close,
        volume=10.0,
    )


def bars() -> tuple[Bar, ...]:
    start = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    return (bar_at(start), bar_at(start + timedelta(minutes=15), close=100.5))


def store_at(root: Path) -> CanonicalBarStore:
    return CanonicalBarStore(root / "bars.parquet", root / "manifest.json")


def test_frame_round_trip_preserves_canonical_bars() -> None:
    original = bars()
    restored = frame_to_bars(bars_to_frame(original))
    assert restored == original
    assert canonical_content_sha256(restored) == canonical_content_sha256(original)


def test_merge_bars_is_idempotent_for_identical_overlap() -> None:
    original = bars()
    assert merge_bars(original, [original[-1]]) == original


def test_merge_bars_rejects_conflicting_overlap() -> None:
    original = bars()
    conflicting = bar_at(original[-1].open_time, close=100.75)
    with pytest.raises(ValueError, match="conflicting duplicate"):
        merge_bars(original, [conflicting])


@requires_pyarrow
def test_store_writes_and_verifies_parquet_manifest(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    snapshot = store.write(
        bars(),
        protocol_version="df1-eth-15m-short-v1",
        exchange="okx",
        config_sha256="a" * 64,
        history_start=bars()[0].open_time,
        source_commit="deadbeef",
        as_of=datetime(2026, 8, 1, 0, 30, tzinfo=UTC),
        created_at=datetime(2026, 8, 1, 0, 30, tzinfo=UTC),
    )
    restored = store.read()
    assert restored == snapshot
    assert snapshot.manifest.row_count == 2
    assert snapshot.manifest.content_sha256 == canonical_content_sha256(bars())


@requires_pyarrow
def test_store_fails_closed_when_parquet_is_tampered(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.write(
        bars(),
        protocol_version="df1-eth-15m-short-v1",
        exchange="okx",
        config_sha256="a" * 64,
        history_start=bars()[0].open_time,
        source_commit="deadbeef",
        as_of=datetime(2026, 8, 1, 0, 30, tzinfo=UTC),
        created_at=datetime(2026, 8, 1, 0, 30, tzinfo=UTC),
    )
    with store.parquet_path.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        store.read()


def test_manifest_rejects_non_hex_source_commit() -> None:
    manifest = CanonicalBarManifest(
        schema_version="canonical-bars-v1",
        protocol_version="df1-eth-15m-short-v1",
        exchange="okx",
        symbol="ETH-USDT-SWAP",
        timeframe="15m",
        row_count=1,
        history_start="2026-08-01T00:00:00+00:00",
        start_open_time="2026-08-01T00:00:00+00:00",
        end_open_time="2026-08-01T00:00:00+00:00",
        latest_close_time="2026-08-01T00:15:00+00:00",
        content_sha256="a" * 64,
        parquet_sha256="b" * 64,
        config_sha256="c" * 64,
        source_commit="not-a-git-id",
        as_of="2026-08-01T00:15:00+00:00",
        created_at="2026-08-01T00:15:00+00:00",
    )
    with pytest.raises(ValueError, match="source_commit"):
        manifest.validate()


def test_store_rejects_partial_snapshot_pair(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.manifest_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="both exist or both be absent"):
        store.read()


def test_manifest_requires_history_start_to_equal_first_bar() -> None:
    manifest = CanonicalBarManifest(
        schema_version="canonical-bars-v1",
        protocol_version="df1-eth-15m-short-v1",
        exchange="okx",
        symbol="ETH-USDT-SWAP",
        timeframe="15m",
        row_count=1,
        history_start="2026-07-31T23:45:00+00:00",
        start_open_time="2026-08-01T00:00:00+00:00",
        end_open_time="2026-08-01T00:00:00+00:00",
        latest_close_time="2026-08-01T00:15:00+00:00",
        content_sha256="a" * 64,
        parquet_sha256="b" * 64,
        config_sha256="c" * 64,
        source_commit="deadbeef",
        as_of="2026-08-01T00:15:00+00:00",
        created_at="2026-08-01T00:15:00+00:00",
    )
    with pytest.raises(ValueError, match="history_start must equal"):
        manifest.validate()
