from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Any

from darkforest_one.governance.config import FROZEN_HOLDOUT_START
from darkforest_one.judgment.label_validation import LABEL_SCHEMA_VERSION

JUDGMENT_ARTIFACT_SCHEMA_VERSION = "judgment-artifacts-v1"
PREDICTION_SCHEMA_VERSION = "judgment-predictions-v1"


def _parse_utc(name: str, value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")
    return parsed


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _is_git_identifier(value: str) -> bool:
    return 7 <= len(value) <= 64 and all(
        character in "0123456789abcdef" for character in value
    )


@dataclass(frozen=True, slots=True)
class JudgmentArtifactManifest:
    schema_version: str
    label_schema_version: str
    prediction_schema_version: str
    protocol_version: str
    label_version: str
    model_version: str
    strategy_version: str
    exchange: str
    symbol: str
    timeframe: str
    side: str
    feature_columns: tuple[str, ...]
    threshold: float
    stop_atr: float
    target_atr: float
    max_holding_bars: int
    fee_bps_round_trip: float
    slippage_bps_round_trip: float
    development_cutoff: str
    label_count: int
    candidate_label_count: int
    control_label_count: int
    censored_pair_count: int
    prediction_count: int
    accepted_count: int
    fold_count: int
    start_signal_time: str
    end_signal_time: str
    labels_content_sha256: str
    predictions_content_sha256: str
    metrics_content_sha256: str
    model_content_sha256: str
    labels_parquet_sha256: str
    predictions_parquet_sha256: str
    metrics_sha256: str
    model_sha256: str
    candidate_content_sha256: str
    candidate_manifest_sha256: str
    candidate_config_sha256: str
    canonical_content_sha256: str
    canonical_parquet_sha256: str
    canonical_config_sha256: str
    judgment_config_sha256: str
    canonical_source_commit: str
    candidate_source_commit: str
    source_commit: str
    lightgbm_version: str
    sklearn_version: str
    final_model_iteration: int
    gate_passed: bool
    as_of: str
    created_at: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> JudgmentArtifactManifest:
        values = dict(raw)
        feature_columns = values.get("feature_columns")
        if isinstance(feature_columns, list) and all(
            isinstance(value, str) for value in feature_columns
        ):
            values["feature_columns"] = tuple(feature_columns)
        try:
            manifest = cls(**values)
        except TypeError as exc:
            raise ValueError("invalid judgment artifact manifest schema") from exc
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if self.schema_version != JUDGMENT_ARTIFACT_SCHEMA_VERSION:
            raise ValueError("unsupported judgment artifact manifest schema_version")
        if self.label_schema_version != LABEL_SCHEMA_VERSION:
            raise ValueError("unsupported judgment label schema_version")
        if self.prediction_schema_version != PREDICTION_SCHEMA_VERSION:
            raise ValueError("unsupported judgment prediction schema_version")
        identifiers = (
            self.label_schema_version,
            self.protocol_version,
            self.label_version,
            self.model_version,
            self.strategy_version,
            self.exchange,
            self.symbol,
            self.timeframe,
            self.side,
            self.lightgbm_version,
            self.sklearn_version,
        )
        if not all(identifiers):
            raise ValueError("judgment artifact manifest identifiers cannot be empty")
        if not self.feature_columns or len(set(self.feature_columns)) != len(
            self.feature_columns
        ):
            raise ValueError("feature_columns must be non-empty and unique")
        numeric = (
            self.threshold,
            self.stop_atr,
            self.target_atr,
            self.fee_bps_round_trip,
            self.slippage_bps_round_trip,
        )
        if not all(isfinite(value) for value in numeric):
            raise ValueError("judgment protocol numeric values must be finite")
        if self.stop_atr <= 0.0 or self.target_atr <= self.stop_atr:
            raise ValueError("judgment stop/target values are invalid")
        if self.fee_bps_round_trip < 0.0 or self.slippage_bps_round_trip < 0.0:
            raise ValueError("judgment costs cannot be negative")
        if self.max_holding_bars <= 0 or self.final_model_iteration <= 0:
            raise ValueError("holding bars and final model iteration must be positive")
        counts = (
            self.label_count,
            self.candidate_label_count,
            self.control_label_count,
            self.censored_pair_count,
            self.prediction_count,
            self.accepted_count,
            self.fold_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("judgment artifact counts cannot be negative")
        if self.label_count != self.candidate_label_count + self.control_label_count:
            raise ValueError("judgment label counts do not reconcile")
        if self.candidate_label_count != self.control_label_count:
            raise ValueError("judgment labels must retain candidate/control pairs")
        if self.prediction_count > self.candidate_label_count:
            raise ValueError("prediction_count cannot exceed candidate_label_count")
        if self.accepted_count > self.prediction_count:
            raise ValueError("accepted_count cannot exceed prediction_count")
        if self.fold_count <= 0 or self.prediction_count <= 0:
            raise ValueError("judgment evaluation requires folds and predictions")
        if not isinstance(self.gate_passed, bool):
            raise ValueError("gate_passed must be a boolean")
        start = _parse_utc("start_signal_time", self.start_signal_time)
        end = _parse_utc("end_signal_time", self.end_signal_time)
        as_of = _parse_utc("as_of", self.as_of)
        cutoff = _parse_utc("development_cutoff", self.development_cutoff)
        created_at = _parse_utc("created_at", self.created_at)
        if start > end or end > as_of:
            raise ValueError("judgment signal-time range is invalid")
        if as_of > cutoff:
            raise ValueError("judgment development artifacts cannot consume holdout data")
        if cutoff > FROZEN_HOLDOUT_START:
            raise ValueError("judgment development cutoff cannot move beyond frozen holdout")
        if created_at < as_of:
            raise ValueError("created_at cannot precede as_of")
        for name, value in self._digests().items():
            if not _is_sha256(value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        for name, value in (
            ("canonical_source_commit", self.canonical_source_commit),
            ("candidate_source_commit", self.candidate_source_commit),
            ("source_commit", self.source_commit),
        ):
            if not _is_git_identifier(value):
                raise ValueError(f"{name} must be a lowercase hexadecimal Git identifier")

    def _digests(self) -> dict[str, str]:
        return {
            "labels_content_sha256": self.labels_content_sha256,
            "predictions_content_sha256": self.predictions_content_sha256,
            "metrics_content_sha256": self.metrics_content_sha256,
            "model_content_sha256": self.model_content_sha256,
            "labels_parquet_sha256": self.labels_parquet_sha256,
            "predictions_parquet_sha256": self.predictions_parquet_sha256,
            "metrics_sha256": self.metrics_sha256,
            "model_sha256": self.model_sha256,
            "candidate_content_sha256": self.candidate_content_sha256,
            "candidate_manifest_sha256": self.candidate_manifest_sha256,
            "candidate_config_sha256": self.candidate_config_sha256,
            "canonical_content_sha256": self.canonical_content_sha256,
            "canonical_parquet_sha256": self.canonical_parquet_sha256,
            "canonical_config_sha256": self.canonical_config_sha256,
            "judgment_config_sha256": self.judgment_config_sha256,
        }
