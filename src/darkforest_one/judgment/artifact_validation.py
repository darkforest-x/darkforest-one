from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from darkforest_one.judgment.artifact_manifest import JudgmentArtifactManifest
from darkforest_one.judgment.content import (
    frame_content_sha256,
    json_content_sha256,
    text_content_sha256,
)
from darkforest_one.judgment.metrics_reconciliation import (
    validate_metrics_against_artifacts,
)
from darkforest_one.judgment.model import TrainedRegressor

PREDICTION_COLUMNS = (
    "sample_id",
    "candidate_id",
    "control_id",
    "sample_kind",
    "signal_time",
    "fold_id",
    "expected_net_return",
    "threshold",
    "accepted",
    "actual_net_return",
    "gross_return",
    "fee_return",
    "slippage_return",
)


def reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value is forbidden: {value}")


def metrics_json(metrics: dict[str, Any]) -> str:
    return json.dumps(
        metrics,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"


def validate_prediction_frame(frame: pd.DataFrame) -> None:
    if tuple(frame.columns) != PREDICTION_COLUMNS:
        raise ValueError("judgment prediction columns do not match the frozen schema")
    if frame.empty:
        raise ValueError("judgment predictions cannot be empty")
    for column in ("sample_id", "candidate_id", "control_id", "sample_kind"):
        if frame[column].isna().any() or (frame[column].astype(str).str.len() == 0).any():
            raise ValueError(f"judgment prediction {column} values cannot be empty")
    if set(frame["sample_kind"].astype(str)) != {"candidate"}:
        raise ValueError("judgment predictions must contain candidate rows only")
    for column in ("sample_id", "candidate_id"):
        if frame[column].astype(str).duplicated().any():
            raise ValueError(f"judgment prediction {column} values must be unique")
    dtype = frame["signal_time"].dtype
    if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
        raise ValueError("judgment prediction signal_time must be timezone-aware UTC")
    if not pd.api.types.is_integer_dtype(frame["fold_id"].dtype):
        raise ValueError("judgment prediction fold_id must use an integer dtype")
    if (frame["fold_id"] < 0).any():
        raise ValueError("judgment prediction fold_id cannot be negative")
    if not pd.api.types.is_bool_dtype(frame["accepted"].dtype):
        raise ValueError("judgment prediction accepted must use a boolean dtype")
    numeric_columns = (
        "expected_net_return",
        "threshold",
        "actual_net_return",
        "gross_return",
        "fee_return",
        "slippage_return",
    )
    numeric = frame.loc[:, list(numeric_columns)].to_numpy(dtype="float64")
    if not np.isfinite(numeric).all():
        raise ValueError("judgment prediction numeric values must be finite")
    if (frame[["fee_return", "slippage_return"]] < 0.0).any(axis=None):
        raise ValueError("judgment prediction costs cannot be negative")
    expected_net = (
        frame["gross_return"] - frame["fee_return"] - frame["slippage_return"]
    )
    if not np.allclose(
        frame["actual_net_return"],
        expected_net,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("judgment prediction net return does not reconcile")
    expected_accepted = frame["expected_net_return"] >= frame["threshold"]
    if not frame["accepted"].equals(expected_accepted):
        raise ValueError("judgment prediction accepted flag does not match threshold")
    ordered = frame.sort_values(["fold_id", "signal_time"], kind="stable").reset_index(
        drop=True
    )
    if not frame.reset_index(drop=True).equals(ordered):
        raise ValueError("judgment predictions must be stably ordered by fold and time")


def validate_predictions_against_labels(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
) -> None:
    candidates = labels.loc[labels["sample_kind"].astype(str) == "candidate"].copy()
    candidates.index = candidates["sample_id"].astype(str)
    prediction_ids = predictions["sample_id"].astype(str).tolist()
    if not set(prediction_ids).issubset(set(candidates.index)):
        raise ValueError("judgment predictions reference unknown candidate labels")
    expected = candidates.loc[prediction_ids].reset_index(drop=True)
    comparisons = (
        (predictions["candidate_id"].astype(str), expected["candidate_id"].astype(str)),
        (predictions["control_id"].astype(str), expected["control_id"].astype(str)),
        (predictions["signal_time"], expected["signal_time"]),
    )
    if any(
        not left.reset_index(drop=True).equals(right.reset_index(drop=True))
        for left, right in comparisons
    ):
        raise ValueError("judgment predictions do not match candidate label lineage")
    numeric = (
        ("actual_net_return", "net_return"),
        ("gross_return", "gross_return"),
        ("fee_return", "fee_return"),
        ("slippage_return", "slippage_return"),
    )
    for prediction_column, label_column in numeric:
        if not np.allclose(
            predictions[prediction_column].to_numpy(dtype="float64"),
            expected[label_column].to_numpy(dtype="float64"),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError("judgment prediction economics do not match labels")


def validate_loaded_artifacts(
    *,
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: dict[str, Any],
    model_text: str,
    manifest: JudgmentArtifactManifest,
) -> None:
    TrainedRegressor(
        model_text=model_text,
        model_sha256=manifest.model_content_sha256,
        best_iteration=manifest.final_model_iteration,
        feature_columns=manifest.feature_columns,
    ).validate()
    validate_predictions_against_labels(predictions, labels)
    validate_metrics_against_artifacts(
        metrics=metrics,
        predictions=predictions,
        labels=labels,
    )
    candidate_count = int((labels["sample_kind"].astype(str) == "candidate").sum())
    control_count = int((labels["sample_kind"].astype(str) == "control").sum())
    observed = {
        "label_count": len(labels),
        "candidate_label_count": candidate_count,
        "control_label_count": control_count,
        "prediction_count": len(predictions),
        "accepted_count": int(predictions["accepted"].sum()),
        "fold_count": len(metrics["folds"]),
        "censored_pair_count": metrics["censored_pair_count"],
        "gate_passed": metrics["gate"]["passed"],
    }
    if any(getattr(manifest, key) != value for key, value in observed.items()):
        raise ValueError("judgment artifact counts do not match manifest")
    semantic_hashes = (
        (frame_content_sha256(labels), manifest.labels_content_sha256),
        (frame_content_sha256(predictions), manifest.predictions_content_sha256),
        (json_content_sha256(metrics), manifest.metrics_content_sha256),
        (text_content_sha256(model_text), manifest.model_content_sha256),
    )
    if any(actual != expected for actual, expected in semantic_hashes):
        raise ValueError("judgment artifact semantic SHA-256 does not match manifest")
    start = labels["signal_time"].min().isoformat()
    end = labels["signal_time"].max().isoformat()
    if start != manifest.start_signal_time or end != manifest.end_signal_time:
        raise ValueError("judgment signal-time range does not match manifest")
    if labels["label_available_time"].max().to_pydatetime() > datetime.fromisoformat(
        manifest.as_of
    ):
        raise ValueError("judgment labels consume outcomes beyond manifest as_of")
    if set(labels["label_version"].astype(str)) != {manifest.label_version}:
        raise ValueError("judgment label_version does not match manifest")
    label_contract = {
        "protocol_version": manifest.protocol_version,
        "symbol": manifest.symbol,
        "timeframe": manifest.timeframe,
        "side": manifest.side,
    }
    for column, expected in label_contract.items():
        if set(labels[column].astype(str)) != {expected}:
            raise ValueError(f"judgment label {column} does not match manifest")
    if set(predictions["threshold"].astype(float)) != {manifest.threshold}:
        raise ValueError("judgment threshold does not match manifest")
    metric_contract = {
        "protocol_version": manifest.protocol_version,
        "label_version": manifest.label_version,
        "model_version": manifest.model_version,
        "as_of": manifest.as_of,
        "development_cutoff": manifest.development_cutoff,
        "threshold": manifest.threshold,
    }
    if any(metrics[key] != expected for key, expected in metric_contract.items()):
        raise ValueError("judgment metrics protocol does not match manifest")
    if tuple(metrics["feature_columns"]) != manifest.feature_columns:
        raise ValueError("judgment metrics feature_columns do not match manifest")
    if metrics["costs"] != {
        "fee_bps_round_trip": manifest.fee_bps_round_trip,
        "slippage_bps_round_trip": manifest.slippage_bps_round_trip,
    }:
        raise ValueError("judgment metrics costs do not match manifest")
