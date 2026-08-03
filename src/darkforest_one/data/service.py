from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from darkforest_one.data.canonical import (
    CanonicalBarManifest,
    CanonicalBarStore,
    canonical_content_sha256,
    merge_bars,
)
from darkforest_one.data.validator import validate_bar_sequence, validate_closed_tail
from darkforest_one.domain.bar import Bar
from darkforest_one.governance.config import AppConfig


class ClosedBarSource(Protocol):
    def fetch_closed_range(
        self,
        *,
        start_time: datetime,
        end_time: datetime,
    ) -> tuple[Bar, ...]:
        ...


@dataclass(frozen=True, slots=True)
class CanonicalUpdateResult:
    before_count: int
    fetched_count: int
    added_count: int
    after_count: int
    changed: bool
    content_sha256: str
    manifest: CanonicalBarManifest


def update_canonical_bars(
    *,
    config: AppConfig,
    client: ClosedBarSource,
    store: CanonicalBarStore,
    as_of: datetime,
    source_commit: str,
    created_at: datetime | None = None,
) -> CanonicalUpdateResult:
    if as_of.tzinfo is None or as_of.utcoffset() != timedelta(0):
        raise ValueError("as_of must be timezone-aware UTC")
    if created_at is None:
        created_at = datetime.now(UTC)
    if created_at.tzinfo is None or created_at.utcoffset() != timedelta(0):
        raise ValueError("created_at must be timezone-aware UTC")
    if created_at < as_of:
        raise ValueError("created_at cannot precede as_of")

    existing_snapshot = store.read()
    existing = existing_snapshot.bars if existing_snapshot is not None else ()
    start_time = existing[-1].open_time if existing else config.data.history_start
    incoming = client.fetch_closed_range(start_time=start_time, end_time=as_of)
    if existing and not any(bar.open_time == existing[-1].open_time for bar in incoming):
        raise ValueError("incremental fetch did not return the required overlap bar")
    merged = merge_bars(existing, incoming)
    if not merged:
        raise ValueError("OKX returned no closed bars for the configured history range")

    if merged[0].open_time != config.data.history_start:
        raise ValueError("canonical history does not start at configured history_start")
    validate_bar_sequence(merged)
    validate_closed_tail(
        merged,
        as_of=as_of,
        expected_interval=timedelta(minutes=15),
        stale_after_bars=config.data.stale_after_bars,
    )
    before_count = len(existing)
    content_hash = canonical_content_sha256(merged)
    data_config_hash = config.data_fingerprint()
    changed = (
        existing_snapshot is None
        or content_hash != existing_snapshot.manifest.content_sha256
        or data_config_hash != existing_snapshot.manifest.config_sha256
        or config.protocol_version != existing_snapshot.manifest.protocol_version
    )
    if changed:
        snapshot = store.write(
            merged,
            protocol_version=config.protocol_version,
            exchange=config.market.exchange,
            config_sha256=data_config_hash,
            history_start=config.data.history_start,
            source_commit=source_commit,
            as_of=as_of,
            created_at=created_at,
        )
    else:
        if existing_snapshot is None:
            raise RuntimeError("existing snapshot unexpectedly missing")
        snapshot = existing_snapshot

    return CanonicalUpdateResult(
        before_count=before_count,
        fetched_count=len(incoming),
        added_count=len(merged) - before_count,
        after_count=len(merged),
        changed=changed,
        content_sha256=content_hash,
        manifest=snapshot.manifest,
    )


def validate_canonical_bars(
    *,
    config: AppConfig,
    store: CanonicalBarStore,
    as_of: datetime,
) -> CanonicalBarManifest:
    if as_of.tzinfo is None or as_of.utcoffset() != timedelta(0):
        raise ValueError("as_of must be timezone-aware UTC")
    snapshot = store.read()
    if snapshot is None:
        raise FileNotFoundError("canonical snapshot does not exist")
    summary = validate_bar_sequence(snapshot.bars)
    if summary.symbol != config.market.symbol or summary.timeframe != config.market.timeframe:
        raise ValueError("canonical snapshot does not match configured market scope")
    validate_closed_tail(
        snapshot.bars,
        as_of=as_of,
        expected_interval=timedelta(minutes=15),
        stale_after_bars=config.data.stale_after_bars,
    )
    if snapshot.manifest.exchange != config.market.exchange:
        raise ValueError("canonical manifest exchange does not match config")
    if snapshot.manifest.protocol_version != config.protocol_version:
        raise ValueError("canonical manifest protocol_version does not match config")
    if snapshot.manifest.history_start != config.data.history_start.isoformat():
        raise ValueError("canonical manifest history_start does not match config")
    if snapshot.manifest.config_sha256 != config.data_fingerprint():
        raise ValueError("canonical manifest data config fingerprint does not match config")
    return snapshot.manifest
