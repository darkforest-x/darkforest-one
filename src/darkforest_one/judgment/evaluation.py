from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import TypeAlias

import numpy as np
import pandas as pd

JsonScalar: TypeAlias = bool | int | float | str | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]

ECONOMIC_RETURN_COLUMNS = (
    "gross_return",
    "fee_return",
    "slippage_return",
    "net_return",
)


def mean_absolute_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    actual_array = np.asarray(actual, dtype="float64")
    predicted_array = np.asarray(predicted, dtype="float64")
    if actual_array.ndim != 1 or predicted_array.ndim != 1:
        raise ValueError("MAE inputs must be one-dimensional")
    if len(actual_array) == 0 or len(actual_array) != len(predicted_array):
        raise ValueError("MAE inputs must be non-empty and have equal length")
    if not np.isfinite(actual_array).all() or not np.isfinite(predicted_array).all():
        raise ValueError("MAE inputs must be finite")
    return float(np.mean(np.abs(actual_array - predicted_array)))


def economic_metrics(
    frame: pd.DataFrame,
    *,
    net_return_column: str = "net_return",
) -> JsonObject:
    """Return JSON-safe, additive and per-sample economic summaries.

    ``fee_return`` and ``slippage_return`` are positive costs in the frozen label
    contract. Empty cohorts retain an explicit zero count/sum and ``None`` for
    statistics that have no defined denominator.
    """

    required = {
        "gross_return",
        "fee_return",
        "slippage_return",
        net_return_column,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"economic metric columns are missing: {missing}")

    count = len(frame)
    if count == 0:
        return {
            "count": 0,
            "gross_return_sum": 0.0,
            "gross_return_mean": None,
            "fee_return_sum": 0.0,
            "fee_return_mean": None,
            "slippage_return_sum": 0.0,
            "slippage_return_mean": None,
            "net_return_sum": 0.0,
            "net_return_mean": None,
            "win_rate": None,
        }

    source_columns = {
        "gross_return": "gross_return",
        "fee_return": "fee_return",
        "slippage_return": "slippage_return",
        "net_return": net_return_column,
    }
    arrays: dict[str, np.ndarray] = {}
    for output_name, column in source_columns.items():
        values = frame[column].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"{column} values must be finite")
        arrays[output_name] = values

    net_returns = arrays["net_return"]
    result: JsonObject = {"count": int(count)}
    for name, values in arrays.items():
        result[f"{name}_sum"] = float(np.sum(values, dtype="float64"))
        result[f"{name}_mean"] = float(np.mean(values))
    result["win_rate"] = float(np.mean(net_returns > 0.0))
    return result


def prediction_metrics(
    predictions: pd.DataFrame,
    controls: pd.DataFrame,
) -> JsonObject:
    required = {
        "candidate_id",
        "actual_net_return",
        "expected_net_return",
        "accepted",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"prediction metric columns are missing: {missing}")
    if predictions.empty:
        raise ValueError("prediction metrics require at least one prediction")

    actual = predictions["actual_net_return"].to_numpy(dtype="float64")
    expected = predictions["expected_net_return"].to_numpy(dtype="float64")
    accepted_mask = predictions["accepted"].to_numpy(dtype="bool")
    accepted_predictions = predictions.loc[accepted_mask]
    accepted_controls = _accepted_matched_controls(
        predictions=predictions,
        controls=controls,
        accepted_predictions=accepted_predictions,
    )
    return {
        "mae": mean_absolute_error(actual.tolist(), expected.tolist()),
        "accepted": economic_metrics(
            accepted_predictions,
            net_return_column="actual_net_return",
        ),
        "accepted_matched_controls": economic_metrics(accepted_controls),
        "all_candidates": economic_metrics(
            predictions,
            net_return_column="actual_net_return",
        ),
        "controls": economic_metrics(controls),
    }


def _accepted_matched_controls(
    *,
    predictions: pd.DataFrame,
    controls: pd.DataFrame,
    accepted_predictions: pd.DataFrame,
) -> pd.DataFrame:
    if "candidate_id" not in controls.columns:
        raise ValueError("matched controls must contain candidate_id")
    prediction_ids = predictions["candidate_id"].astype(str)
    control_ids = controls["candidate_id"].astype(str)
    if prediction_ids.duplicated().any() or control_ids.duplicated().any():
        raise ValueError("prediction/control candidate_id values must be unique")
    if set(prediction_ids) != set(control_ids):
        raise ValueError("predictions and controls must form the same matched candidate set")
    accepted_ids = accepted_predictions["candidate_id"].astype(str).tolist()
    indexed = controls.copy()
    indexed.index = control_ids
    return indexed.loc[accepted_ids].reset_index(drop=True)


def merge_metric_context(
    metrics: Mapping[str, JsonValue],
    **context: JsonValue,
) -> JsonObject:
    """Build a plain JSON object without leaking NumPy/pandas scalar types."""

    merged: JsonObject = dict(context)
    for key, value in metrics.items():
        if isinstance(value, float) and not isfinite(value):
            raise ValueError(f"metric {key} must be finite")
        merged[key] = value
    return merged
