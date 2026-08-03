from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pandas as pd

from darkforest_one.data.validator import validate_bar_sequence
from darkforest_one.domain.bar import Bar
from darkforest_one.governance.manifest import digest_file

CANONICAL_SCHEMA_VERSION = "canonical-bars-v1"
BAR_COLUMNS = (
    "symbol",
    "timeframe",
    "open_time",
    "close_time",
    "available_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
)


def bars_to_frame(bars: Iterable[Bar]) -> pd.DataFrame:
    materialized = tuple(bars)
    if not materialized:
        return pd.DataFrame(columns=list(BAR_COLUMNS))
    validate_bar_sequence(materialized)
    records = [asdict(bar) for bar in materialized]
    frame = pd.DataFrame.from_records(records, columns=list(BAR_COLUMNS))
    for column in ("open_time", "close_time", "available_time"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = frame[column].astype("float64")
    return frame


def frame_to_bars(frame: pd.DataFrame) -> tuple[Bar, ...]:
    missing = set(BAR_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"canonical frame is missing columns: {sorted(missing)}")
    if frame.empty:
        return ()

    normalized = frame.loc[:, list(BAR_COLUMNS)].copy()
    for column in ("open_time", "close_time", "available_time"):
        normalized[column] = pd.to_datetime(normalized[column], utc=True)
    normalized = normalized.sort_values("open_time", kind="stable").reset_index(drop=True)

    records = cast(list[dict[str, Any]], normalized.to_dict(orient="records"))
    bars = tuple(
        Bar(
            symbol=str(row["symbol"]),
            timeframe=str(row["timeframe"]),
            open_time=pd.Timestamp(row["open_time"]).to_pydatetime(),
            close_time=pd.Timestamp(row["close_time"]).to_pydatetime(),
            available_time=pd.Timestamp(row["available_time"]).to_pydatetime(),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row["volume"]),
        )
        for row in records
    )
    validate_bar_sequence(bars)
    return bars


def merge_bars(existing: Iterable[Bar], incoming: Iterable[Bar]) -> tuple[Bar, ...]:
    by_open_time: dict[datetime, Bar] = {}
    for bar in chain(existing, incoming):
        bar.validate()
        previous = by_open_time.get(bar.open_time)
        if previous is not None and previous != bar:
            raise ValueError(f"conflicting duplicate bar at {bar.open_time.isoformat()}")
        by_open_time[bar.open_time] = bar
    if not by_open_time:
        return ()
    merged = tuple(by_open_time[key] for key in sorted(by_open_time))
    validate_bar_sequence(merged)
    return merged


def canonical_content_sha256(bars: Iterable[Bar]) -> str:
    digest = sha256()
    for bar in tuple(bars):
        bar.validate()
        fields = (
            bar.symbol,
            bar.timeframe,
            bar.open_time.isoformat(),
            bar.close_time.isoformat(),
            bar.available_time.isoformat(),
            bar.open.hex(),
            bar.high.hex(),
            bar.low.hex(),
            bar.close.hex(),
            bar.volume.hex(),
        )
        digest.update("\t".join(fields).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CanonicalBarManifest:
    schema_version: str
    protocol_version: str
    exchange: str
    symbol: str
    timeframe: str
    row_count: int
    history_start: str
    start_open_time: str
    end_open_time: str
    latest_close_time: str
    content_sha256: str
    parquet_sha256: str
    config_sha256: str
    source_commit: str
    as_of: str
    created_at: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CanonicalBarManifest:
        try:
            manifest = cls(**raw)
        except TypeError as exc:
            raise ValueError("invalid canonical manifest schema") from exc
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if self.schema_version != CANONICAL_SCHEMA_VERSION:
            raise ValueError("unsupported canonical manifest schema_version")
        required = (
            self.protocol_version,
            self.exchange,
            self.symbol,
            self.timeframe,
            self.history_start,
            self.start_open_time,
            self.end_open_time,
            self.latest_close_time,
            self.config_sha256,
            self.source_commit,
            self.as_of,
            self.created_at,
        )
        if not all(required):
            raise ValueError("canonical manifest identifiers cannot be empty")
        if self.row_count <= 0:
            raise ValueError("canonical manifest row_count must be positive")
        for name, value in (
            ("content_sha256", self.content_sha256),
            ("parquet_sha256", self.parquet_sha256),
            ("config_sha256", self.config_sha256),
        ):
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        timestamps: dict[str, datetime] = {}
        for name, value in (
            ("history_start", self.history_start),
            ("start_open_time", self.start_open_time),
            ("end_open_time", self.end_open_time),
            ("latest_close_time", self.latest_close_time),
            ("as_of", self.as_of),
            ("created_at", self.created_at),
        ):
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
                raise ValueError(f"{name} must be timezone-aware UTC")
            timestamps[name] = parsed
        if timestamps["history_start"] != timestamps["start_open_time"]:
            raise ValueError("history_start must equal start_open_time")
        if not timestamps["start_open_time"] <= timestamps["end_open_time"]:
            raise ValueError("start_open_time cannot be later than end_open_time")
        if not timestamps["end_open_time"] < timestamps["latest_close_time"]:
            raise ValueError("latest_close_time must be later than end_open_time")
        if timestamps["latest_close_time"] > timestamps["as_of"]:
            raise ValueError("as_of cannot precede latest_close_time")
        if timestamps["as_of"] > timestamps["created_at"]:
            raise ValueError("created_at cannot precede as_of")
        if not (7 <= len(self.source_commit) <= 64) or any(
            character not in "0123456789abcdef" for character in self.source_commit
        ):
            raise ValueError("source_commit must be a lowercase hexadecimal Git identifier")


@dataclass(frozen=True, slots=True)
class CanonicalSnapshot:
    bars: tuple[Bar, ...]
    manifest: CanonicalBarManifest


@dataclass(frozen=True, slots=True)
class CanonicalBarStore:
    parquet_path: Path
    manifest_path: Path

    def _assert_consistent_presence(self) -> bool:
        parquet_exists = self.parquet_path.is_file()
        manifest_exists = self.manifest_path.is_file()
        if parquet_exists != manifest_exists:
            raise ValueError(
                "canonical parquet and manifest must either both exist or both be absent"
            )
        return parquet_exists

    def read(self) -> CanonicalSnapshot | None:
        if not self._assert_consistent_presence():
            return None
        raw_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, dict):
            raise ValueError("canonical manifest root must be an object")
        manifest = CanonicalBarManifest.from_dict(raw_manifest)
        actual_parquet_sha = digest_file(self.parquet_path).sha256
        if actual_parquet_sha != manifest.parquet_sha256:
            raise ValueError("canonical parquet SHA-256 does not match manifest")

        bars = frame_to_bars(pd.read_parquet(self.parquet_path))
        if len(bars) != manifest.row_count:
            raise ValueError("canonical row_count does not match manifest")
        if canonical_content_sha256(bars) != manifest.content_sha256:
            raise ValueError("canonical content SHA-256 does not match manifest")
        if bars[0].symbol != manifest.symbol or bars[0].timeframe != manifest.timeframe:
            raise ValueError("canonical market metadata does not match manifest")
        if bars[0].open_time.isoformat() != manifest.start_open_time:
            raise ValueError("canonical start_open_time does not match manifest")
        if bars[0].open_time.isoformat() != manifest.history_start:
            raise ValueError("canonical history_start does not match manifest")
        if bars[-1].open_time.isoformat() != manifest.end_open_time:
            raise ValueError("canonical end_open_time does not match manifest")
        if bars[-1].close_time.isoformat() != manifest.latest_close_time:
            raise ValueError("canonical latest_close_time does not match manifest")
        return CanonicalSnapshot(bars=bars, manifest=manifest)

    def write(
        self,
        bars: Iterable[Bar],
        *,
        protocol_version: str,
        exchange: str,
        config_sha256: str,
        history_start: datetime,
        source_commit: str,
        as_of: datetime,
        created_at: datetime,
    ) -> CanonicalSnapshot:
        materialized = tuple(bars)
        if not materialized:
            raise ValueError("cannot persist an empty canonical bar sequence")
        validate_bar_sequence(materialized)
        if as_of.tzinfo is None or as_of.utcoffset() != timedelta(0):
            raise ValueError("as_of must be timezone-aware UTC")
        if created_at.tzinfo is None or created_at.utcoffset() != timedelta(0):
            raise ValueError("created_at must be timezone-aware UTC")
        if created_at < as_of:
            raise ValueError("created_at cannot precede as_of")
        if history_start.tzinfo is None or history_start.utcoffset() != timedelta(0):
            raise ValueError("history_start must be timezone-aware UTC")
        if history_start != materialized[0].open_time:
            raise ValueError("history_start must equal the first canonical open_time")
        if not protocol_version or not exchange:
            raise ValueError("protocol_version and exchange cannot be empty")
        if len(config_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in config_sha256
        ):
            raise ValueError("config_sha256 must be a lowercase SHA-256 digest")
        if not (7 <= len(source_commit) <= 64) or any(
            character not in "0123456789abcdef" for character in source_commit
        ):
            raise ValueError("source_commit must be a lowercase hexadecimal Git identifier")

        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        token = uuid4().hex
        parquet_tmp = self.parquet_path.with_name(f".{self.parquet_path.name}.{token}.tmp")
        manifest_tmp = self.manifest_path.with_name(f".{self.manifest_path.name}.{token}.tmp")
        try:
            bars_to_frame(materialized).to_parquet(
                parquet_tmp,
                engine="pyarrow",
                compression="zstd",
                index=False,
            )
            parquet_sha = digest_file(parquet_tmp).sha256
            manifest = CanonicalBarManifest(
                schema_version=CANONICAL_SCHEMA_VERSION,
                protocol_version=protocol_version,
                exchange=exchange,
                symbol=materialized[0].symbol,
                timeframe=materialized[0].timeframe,
                row_count=len(materialized),
                history_start=history_start.isoformat(),
                start_open_time=materialized[0].open_time.isoformat(),
                end_open_time=materialized[-1].open_time.isoformat(),
                latest_close_time=materialized[-1].close_time.isoformat(),
                content_sha256=canonical_content_sha256(materialized),
                parquet_sha256=parquet_sha,
                config_sha256=config_sha256,
                source_commit=source_commit,
                as_of=as_of.isoformat(),
                created_at=created_at.isoformat(),
            )
            manifest.validate()
            manifest_tmp.write_text(
                json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(parquet_tmp, self.parquet_path)
            os.replace(manifest_tmp, self.manifest_path)
        finally:
            parquet_tmp.unlink(missing_ok=True)
            manifest_tmp.unlink(missing_ok=True)

        snapshot = self.read()
        if snapshot is None:
            raise RuntimeError("canonical snapshot disappeared after atomic write")
        return snapshot
