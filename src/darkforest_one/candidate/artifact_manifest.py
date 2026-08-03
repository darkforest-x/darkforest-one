from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from darkforest_one.candidate.content import (
    candidate_content_sha256,
    candidate_rows_content_sha256,
    control_rows_content_sha256,
)
from darkforest_one.candidate.schema import (
    CANDIDATE_DATASET_SCHEMA_VERSION,
    DENSITY_DIAGNOSTICS_SCHEMA_VERSION,
    CandidateDataset,
)

CANDIDATE_ARTIFACT_SCHEMA_VERSION = "candidate-artifacts-v1"


def _is_lowercase_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def parse_utc(name: str, value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")
    return parsed


def reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value is forbidden: {value}")


def diagnostics_json(diagnostics: dict[str, Any]) -> str:
    return json.dumps(
        diagnostics,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"


def validate_density_diagnostics(diagnostics: dict[str, Any]) -> None:
    if diagnostics.get("schema_version") != DENSITY_DIAGNOSTICS_SCHEMA_VERSION:
        raise ValueError("unsupported density diagnostics schema_version")
    for name in (
        "bar_count",
        "warmup_or_invalid_bar_count",
        "eligible_count",
        "candidate_count",
        "control_count",
    ):
        value = diagnostics.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"density diagnostics {name} must be a non-negative integer")
    if diagnostics["bar_count"] != (
        diagnostics["warmup_or_invalid_bar_count"] + diagnostics["eligible_count"]
    ):
        raise ValueError("density diagnostics bar counts do not reconcile")
    if diagnostics["candidate_count"] != diagnostics["control_count"]:
        raise ValueError("density diagnostics candidate/control counts do not reconcile")
    diagnostics_json(diagnostics)


@dataclass(frozen=True, slots=True)
class CandidateArtifactManifest:
    schema_version: str
    dataset_schema_version: str
    protocol_version: str
    candidate_version: str
    matcher_version: str
    control_seed: str
    exchange: str
    symbol: str
    timeframe: str
    side: str
    row_count: int
    candidate_count: int
    control_count: int
    eligible_count: int
    warmup_or_invalid_bar_count: int
    start_signal_time: str | None
    end_signal_time: str | None
    dataset_content_sha256: str
    candidate_content_sha256: str
    control_content_sha256: str
    parquet_sha256: str
    diagnostics_sha256: str
    canonical_content_sha256: str
    canonical_parquet_sha256: str
    canonical_config_sha256: str
    candidate_config_sha256: str
    canonical_source_commit: str
    source_commit: str
    as_of: str
    created_at: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CandidateArtifactManifest:
        try:
            manifest = cls(**raw)
        except TypeError as exc:
            raise ValueError("invalid candidate artifact manifest schema") from exc
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if self.schema_version != CANDIDATE_ARTIFACT_SCHEMA_VERSION:
            raise ValueError("unsupported candidate artifact manifest schema_version")
        if self.dataset_schema_version != CANDIDATE_DATASET_SCHEMA_VERSION:
            raise ValueError("unsupported candidate dataset schema_version")
        required = (
            self.protocol_version,
            self.candidate_version,
            self.matcher_version,
            self.control_seed,
            self.exchange,
            self.symbol,
            self.timeframe,
            self.side,
        )
        if not all(required):
            raise ValueError("candidate artifact manifest identifiers cannot be empty")
        counts = (
            self.row_count,
            self.candidate_count,
            self.control_count,
            self.eligible_count,
            self.warmup_or_invalid_bar_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("candidate artifact manifest counts cannot be negative")
        if self.row_count != self.candidate_count + self.control_count:
            raise ValueError("candidate artifact row_count does not reconcile")
        if self.candidate_count != self.control_count:
            raise ValueError("candidate artifact controls must be exactly 1:1")
        if self.candidate_count > self.eligible_count:
            raise ValueError("candidate_count cannot exceed eligible_count")
        self._validate_signal_range()
        for name, value in self._digests().items():
            if not _is_lowercase_sha256(value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        for name, value in (
            ("canonical_source_commit", self.canonical_source_commit),
            ("source_commit", self.source_commit),
        ):
            if not (7 <= len(value) <= 64) or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise ValueError(f"{name} must be a lowercase hexadecimal Git identifier")
        as_of = parse_utc("as_of", self.as_of)
        if parse_utc("created_at", self.created_at) < as_of:
            raise ValueError("created_at cannot precede as_of")
        if self.end_signal_time is not None:
            if parse_utc("end_signal_time", self.end_signal_time) > as_of:
                raise ValueError("end_signal_time cannot be later than as_of")

    def _validate_signal_range(self) -> None:
        if self.row_count == 0:
            if self.start_signal_time is not None or self.end_signal_time is not None:
                raise ValueError("empty candidate artifact cannot have a signal-time range")
            return
        if self.start_signal_time is None or self.end_signal_time is None:
            raise ValueError("non-empty candidate artifact requires a signal-time range")
        start = parse_utc("start_signal_time", self.start_signal_time)
        end = parse_utc("end_signal_time", self.end_signal_time)
        if start > end:
            raise ValueError("start_signal_time cannot be later than end_signal_time")

    def _digests(self) -> dict[str, str]:
        return {
            "dataset_content_sha256": self.dataset_content_sha256,
            "candidate_content_sha256": self.candidate_content_sha256,
            "control_content_sha256": self.control_content_sha256,
            "parquet_sha256": self.parquet_sha256,
            "diagnostics_sha256": self.diagnostics_sha256,
            "canonical_content_sha256": self.canonical_content_sha256,
            "canonical_parquet_sha256": self.canonical_parquet_sha256,
            "canonical_config_sha256": self.canonical_config_sha256,
            "candidate_config_sha256": self.candidate_config_sha256,
        }


@dataclass(frozen=True, slots=True)
class CandidateArtifactSnapshot:
    dataset: CandidateDataset
    manifest: CandidateArtifactManifest


def build_candidate_manifest(
    dataset: CandidateDataset,
    **values: Any,
) -> CandidateArtifactManifest:
    frame = dataset.frame
    manifest = CandidateArtifactManifest(
        schema_version=CANDIDATE_ARTIFACT_SCHEMA_VERSION,
        dataset_schema_version=CANDIDATE_DATASET_SCHEMA_VERSION,
        row_count=len(frame),
        candidate_count=int((frame["sample_kind"] == "candidate").sum()),
        control_count=int((frame["sample_kind"] == "control").sum()),
        eligible_count=int(dataset.diagnostics["eligible_count"]),
        warmup_or_invalid_bar_count=int(
            dataset.diagnostics["warmup_or_invalid_bar_count"]
        ),
        start_signal_time=None if frame.empty else frame["signal_time"].min().isoformat(),
        end_signal_time=None if frame.empty else frame["signal_time"].max().isoformat(),
        dataset_content_sha256=candidate_content_sha256(frame),
        candidate_content_sha256=candidate_rows_content_sha256(frame),
        control_content_sha256=control_rows_content_sha256(frame),
        **values,
    )
    manifest.validate()
    return manifest
