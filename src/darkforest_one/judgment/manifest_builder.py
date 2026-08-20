from __future__ import annotations

from typing import Any

import pandas as pd

from darkforest_one.judgment.artifact_manifest import (
    JUDGMENT_ARTIFACT_SCHEMA_VERSION,
    PREDICTION_SCHEMA_VERSION,
    JudgmentArtifactManifest,
)
from darkforest_one.judgment.content import (
    frame_content_sha256,
    json_content_sha256,
    text_content_sha256,
)
from darkforest_one.judgment.labels import LABEL_SCHEMA_VERSION
from darkforest_one.judgment.model import TrainedRegressor


def build_manifest(
    *,
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: dict[str, Any],
    model: TrainedRegressor,
    labels_parquet_sha256: str,
    predictions_parquet_sha256: str,
    metrics_sha256: str,
    model_sha256: str,
    values: dict[str, Any],
) -> JudgmentArtifactManifest:
    manifest = JudgmentArtifactManifest(
        schema_version=JUDGMENT_ARTIFACT_SCHEMA_VERSION,
        label_schema_version=LABEL_SCHEMA_VERSION,
        prediction_schema_version=PREDICTION_SCHEMA_VERSION,
        feature_columns=model.feature_columns,
        label_count=len(labels),
        candidate_label_count=int(
            (labels["sample_kind"].astype(str) == "candidate").sum()
        ),
        control_label_count=int(
            (labels["sample_kind"].astype(str) == "control").sum()
        ),
        prediction_count=len(predictions),
        accepted_count=int(predictions["accepted"].sum()),
        fold_count=len(metrics["folds"]),
        start_signal_time=labels["signal_time"].min().isoformat(),
        end_signal_time=labels["signal_time"].max().isoformat(),
        labels_content_sha256=frame_content_sha256(labels),
        predictions_content_sha256=frame_content_sha256(predictions),
        metrics_content_sha256=json_content_sha256(metrics),
        model_content_sha256=text_content_sha256(model.model_text),
        labels_parquet_sha256=labels_parquet_sha256,
        predictions_parquet_sha256=predictions_parquet_sha256,
        metrics_sha256=metrics_sha256,
        model_sha256=model_sha256,
        final_model_iteration=model.best_iteration,
        gate_passed=bool(metrics["gate"]["passed"]),
        **values,
    )
    manifest.validate()
    return manifest
