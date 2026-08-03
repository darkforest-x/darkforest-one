from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class PreparedLabels:
    candidates: pd.DataFrame
    controls_by_candidate: pd.DataFrame


@dataclass(frozen=True, slots=True)
class CausalPartitions:
    raw_train: pd.DataFrame
    train: pd.DataFrame
    raw_calibration: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame


def prepare_labels(
    label_frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
) -> PreparedLabels:
    _validate_feature_columns(feature_columns)
    required = {
        "sample_id",
        "candidate_id",
        "control_id",
        "sample_kind",
        "signal_time",
        "exit_time",
        "label_available_time",
        "gross_return",
        "fee_return",
        "slippage_return",
        "net_return",
        *feature_columns,
    }
    missing = sorted(required.difference(label_frame.columns))
    if missing:
        raise ValueError(f"label frame columns are missing: {missing}")

    frame = label_frame.copy()
    _validate_utc_column(frame, "signal_time")
    _validate_utc_column(frame, "exit_time")
    _validate_utc_column(frame, "label_available_time")
    if (frame["exit_time"] <= frame["signal_time"]).any():
        raise ValueError("label exit_time must be later than signal_time")
    if (frame["label_available_time"] < frame["exit_time"]).any():
        raise ValueError("label_available_time cannot precede exit_time")

    _validate_identifiers(frame)
    candidates = frame.loc[frame["sample_kind"].astype(str) == "candidate"].copy()
    controls = frame.loc[frame["sample_kind"].astype(str) == "control"].copy()
    _validate_pairs(candidates, controls)
    _validate_numeric_values(frame, candidates, feature_columns)

    candidates = candidates.sort_values("signal_time", kind="stable").reset_index(drop=True)
    controls = controls.copy()
    controls.index = controls["candidate_id"].astype(str)
    return PreparedLabels(candidates=candidates, controls_by_candidate=controls)


def purge_crossing_labels(
    frame: pd.DataFrame,
    *,
    next_signal_time: pd.Timestamp,
) -> pd.DataFrame:
    return frame.loc[frame["label_available_time"] <= next_signal_time].copy()


def causal_partitions(
    candidates: pd.DataFrame,
    *,
    test_start_index: int,
    min_train_samples: int,
    calibration_samples: int,
    test_samples: int,
) -> CausalPartitions | None:
    test_end_index = test_start_index + test_samples
    if test_start_index <= 0 or test_end_index > len(candidates):
        return None
    test = candidates.iloc[test_start_index:test_end_index].copy()
    test_start = timestamp(test.iloc[0]["signal_time"])
    for calibration_start_index in range(test_start_index - 1, 0, -1):
        raw_train = candidates.iloc[:calibration_start_index].copy()
        raw_calibration = candidates.iloc[
            calibration_start_index:test_start_index
        ].copy()
        calibration_start = timestamp(raw_calibration.iloc[0]["signal_time"])
        train = purge_crossing_labels(
            raw_train,
            next_signal_time=calibration_start,
        )
        calibration = purge_crossing_labels(
            raw_calibration,
            next_signal_time=test_start,
        )
        if len(train) >= min_train_samples and len(calibration) >= calibration_samples:
            return CausalPartitions(
                raw_train=raw_train,
                train=train,
                raw_calibration=raw_calibration,
                calibration=calibration,
                test=test,
            )
    return None


def matched_controls(
    controls_by_candidate: pd.DataFrame,
    *,
    candidate_ids: Sequence[str],
) -> pd.DataFrame:
    try:
        controls = controls_by_candidate.loc[list(candidate_ids)].copy()
    except KeyError as exc:
        raise ValueError("test candidates are missing matched controls") from exc
    if len(controls) != len(candidate_ids):
        raise ValueError("test candidates must have exactly one matched control")
    return controls.reset_index(drop=True)


def prediction_frame(
    test: pd.DataFrame,
    *,
    expected_net_return: np.ndarray,
    fold_id: int,
    threshold: float,
) -> pd.DataFrame:
    predictions = test.loc[
        :,
        [
            "sample_id",
            "candidate_id",
            "control_id",
            "sample_kind",
            "signal_time",
            "gross_return",
            "fee_return",
            "slippage_return",
            "net_return",
        ],
    ].copy()
    predictions["fold_id"] = int(fold_id)
    predictions["expected_net_return"] = expected_net_return.astype("float64")
    predictions["threshold"] = float(threshold)
    predictions["accepted"] = predictions["expected_net_return"] >= threshold
    predictions = predictions.rename(columns={"net_return": "actual_net_return"})
    return predictions.loc[
        :,
        [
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
        ],
    ].reset_index(drop=True)


def validate_unique_oos_predictions(predictions: pd.DataFrame) -> None:
    for column in ("sample_id", "candidate_id"):
        if predictions[column].astype(str).duplicated().any():
            raise RuntimeError(f"OOS prediction {column} values must be unique")


def timestamp(value: object) -> pd.Timestamp:
    converted = pd.Timestamp(cast(Any, value))
    if converted.tzinfo is None or str(converted.tz) != "UTC":
        raise ValueError("walk-forward timestamps must be timezone-aware UTC")
    return converted


def iso_timestamp(value: object) -> str:
    return timestamp(value).isoformat()


def _validate_feature_columns(feature_columns: tuple[str, ...]) -> None:
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns must be non-empty and unique")
    if any(not column for column in feature_columns):
        raise ValueError("feature_columns cannot contain empty names")


def _validate_identifiers(frame: pd.DataFrame) -> None:
    for column in ("sample_id", "candidate_id", "control_id", "sample_kind"):
        if frame[column].isna().any() or (frame[column].astype(str).str.len() == 0).any():
            raise ValueError(f"label {column} values cannot be empty")
    if frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("label sample_id values must be unique")
    if set(frame["sample_kind"].astype(str)) != {"candidate", "control"}:
        raise ValueError("label frame must contain only candidate and control rows")


def _validate_pairs(candidates: pd.DataFrame, controls: pd.DataFrame) -> None:
    if candidates["candidate_id"].astype(str).duplicated().any():
        raise ValueError("candidate_id values must be unique among candidate rows")
    if controls["candidate_id"].astype(str).duplicated().any():
        raise ValueError("each candidate must have exactly one matched control row")
    if set(candidates["candidate_id"].astype(str)) != set(controls["candidate_id"].astype(str)):
        raise ValueError("candidate/control labels must form complete matched pairs")

    candidate_controls = candidates.set_index(candidates["candidate_id"].astype(str))[
        "control_id"
    ].astype(str)
    control_controls = controls.set_index(controls["candidate_id"].astype(str))[
        "control_id"
    ].astype(str)
    if not candidate_controls.sort_index().equals(control_controls.sort_index()):
        raise ValueError("candidate/control label control_id values do not match")


def _validate_numeric_values(
    frame: pd.DataFrame,
    candidates: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> None:
    features = candidates.loc[:, list(feature_columns)].to_numpy(dtype="float64")
    if not np.isfinite(features).all():
        raise ValueError("candidate feature values must be finite")
    for column in ("gross_return", "fee_return", "slippage_return", "net_return"):
        values = frame[column].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"label {column} values must be finite")


def _validate_utc_column(frame: pd.DataFrame, column: str) -> None:
    dtype = frame[column].dtype
    if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
        raise ValueError(f"label {column} must be timezone-aware UTC")
