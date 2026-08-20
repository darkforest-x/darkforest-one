from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from darkforest_one.governance.manifest import digest_file
from darkforest_one.judgment import artifact_validation
from darkforest_one.judgment.artifact_manifest import JudgmentArtifactManifest
from darkforest_one.judgment.labels import validate_label_frame
from darkforest_one.judgment.manifest_builder import build_manifest as _build_manifest
from darkforest_one.judgment.metrics_validation import validate_metrics
from darkforest_one.judgment.model import TrainedRegressor

PREDICTION_COLUMNS = artifact_validation.PREDICTION_COLUMNS
metrics_json = artifact_validation.metrics_json
reject_json_constant = artifact_validation.reject_json_constant
validate_prediction_frame = artifact_validation.validate_prediction_frame
_validate_predictions_against_labels = (
    artifact_validation.validate_predictions_against_labels
)


@dataclass(frozen=True, slots=True)
class JudgmentArtifactSnapshot:
    labels: pd.DataFrame
    predictions: pd.DataFrame
    metrics: dict[str, Any]
    model_text: str
    manifest: JudgmentArtifactManifest


@dataclass(frozen=True, slots=True)
class JudgmentArtifactStore:
    labels_path: Path
    predictions_path: Path
    metrics_path: Path
    model_path: Path
    manifest_path: Path

    def _paths(self) -> tuple[Path, ...]:
        return (
            self.labels_path,
            self.predictions_path,
            self.metrics_path,
            self.model_path,
            self.manifest_path,
        )

    def _assert_consistent_presence(self) -> bool:
        states = tuple(path.is_file() for path in self._paths())
        if any(states) and not all(states):
            raise ValueError("judgment artifacts must all exist or all be absent")
        return all(states)

    def read(self) -> JudgmentArtifactSnapshot | None:
        if not self._assert_consistent_presence():
            return None
        raw_manifest = json.loads(
            self.manifest_path.read_text(encoding="utf-8"),
            parse_constant=reject_json_constant,
        )
        if not isinstance(raw_manifest, dict):
            raise ValueError("judgment manifest root must be an object")
        manifest = JudgmentArtifactManifest.from_dict(raw_manifest)
        expected_files = (
            (self.labels_path, manifest.labels_parquet_sha256, "labels parquet"),
            (
                self.predictions_path,
                manifest.predictions_parquet_sha256,
                "predictions parquet",
            ),
            (self.metrics_path, manifest.metrics_sha256, "metrics"),
            (self.model_path, manifest.model_sha256, "model"),
        )
        for path, expected, name in expected_files:
            if digest_file(path).sha256 != expected:
                raise ValueError(f"judgment {name} SHA-256 does not match manifest")

        labels = pd.read_parquet(self.labels_path)
        predictions = pd.read_parquet(self.predictions_path)
        metrics = json.loads(
            self.metrics_path.read_text(encoding="utf-8"),
            parse_constant=reject_json_constant,
        )
        model_text = self.model_path.read_text(encoding="utf-8")
        if not isinstance(metrics, dict):
            raise ValueError("judgment metrics root must be an object")
        validate_label_frame(labels, expected_label_version=manifest.label_version)
        validate_prediction_frame(predictions)
        validate_metrics(metrics)
        self._validate_loaded(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model_text=model_text,
            manifest=manifest,
        )
        return JudgmentArtifactSnapshot(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model_text=model_text,
            manifest=manifest,
        )

    def write(
        self,
        *,
        labels: pd.DataFrame,
        predictions: pd.DataFrame,
        metrics: dict[str, Any],
        model: TrainedRegressor,
        manifest_values: dict[str, Any],
    ) -> JudgmentArtifactSnapshot:
        validate_label_frame(labels)
        validate_prediction_frame(predictions)
        validate_metrics(metrics)
        model.validate()
        _validate_predictions_against_labels(predictions, labels)
        for path in self._paths():
            path.parent.mkdir(parents=True, exist_ok=True)

        token = uuid4().hex
        temporary = {
            path: path.with_name(f".{path.name}.{token}.tmp") for path in self._paths()
        }
        try:
            labels.to_parquet(
                temporary[self.labels_path],
                engine="pyarrow",
                compression="zstd",
                index=False,
            )
            predictions.to_parquet(
                temporary[self.predictions_path],
                engine="pyarrow",
                compression="zstd",
                index=False,
            )
            temporary[self.metrics_path].write_text(
                metrics_json(metrics),
                encoding="utf-8",
            )
            temporary[self.model_path].write_text(model.model_text, encoding="utf-8")
            manifest = _build_manifest(
                labels=labels,
                predictions=predictions,
                metrics=metrics,
                model=model,
                labels_parquet_sha256=digest_file(temporary[self.labels_path]).sha256,
                predictions_parquet_sha256=digest_file(
                    temporary[self.predictions_path]
                ).sha256,
                metrics_sha256=digest_file(temporary[self.metrics_path]).sha256,
                model_sha256=digest_file(temporary[self.model_path]).sha256,
                values=manifest_values,
            )
            self._validate_loaded(
                labels=labels,
                predictions=predictions,
                metrics=metrics,
                model_text=model.model_text,
                manifest=manifest,
            )
            temporary[self.manifest_path].write_text(
                json.dumps(asdict(manifest), indent=2, sort_keys=True, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            _publish_with_rollback(temporary=temporary, targets=self._paths())
        finally:
            for path in temporary.values():
                path.unlink(missing_ok=True)
        snapshot = self.read()
        if snapshot is None:
            raise RuntimeError("judgment artifacts disappeared after atomic write")
        return snapshot

    @staticmethod
    def _validate_loaded(
        *,
        labels: pd.DataFrame,
        predictions: pd.DataFrame,
        metrics: dict[str, Any],
        model_text: str,
        manifest: JudgmentArtifactManifest,
    ) -> None:
        validate_label_frame(
            labels,
            expected_label_version=manifest.label_version,
            stop_atr=manifest.stop_atr,
            target_atr=manifest.target_atr,
            max_holding_bars=manifest.max_holding_bars,
            fee_bps_round_trip=manifest.fee_bps_round_trip,
            slippage_bps_round_trip=manifest.slippage_bps_round_trip,
        )
        artifact_validation.validate_loaded_artifacts(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model_text=model_text,
            manifest=manifest,
        )


def _publish_with_rollback(
    *,
    temporary: dict[Path, Path],
    targets: tuple[Path, ...],
) -> None:
    token = uuid4().hex
    backups = {
        path: path.with_name(f".{path.name}.{token}.backup") for path in targets
    }
    existing: set[Path] = set()
    published: list[Path] = []
    try:
        for path in targets:
            if path.is_file():
                shutil.copy2(path, backups[path])
                existing.add(path)
        try:
            for path in targets:
                os.replace(temporary[path], path)
                published.append(path)
        except Exception as publish_error:
            rollback_errors: list[Exception] = []
            for path in reversed(published):
                try:
                    if path in existing:
                        os.replace(backups[path], path)
                    else:
                        path.unlink(missing_ok=True)
                except Exception as rollback_error:
                    rollback_errors.append(rollback_error)
            if rollback_errors:
                raise RuntimeError(
                    "judgment artifact publication and rollback both failed"
                ) from publish_error
            raise
    finally:
        for backup in backups.values():
            backup.unlink(missing_ok=True)
