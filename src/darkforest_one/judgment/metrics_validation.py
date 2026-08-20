from __future__ import annotations

import json
from typing import Any

from darkforest_one.governance.config import FROZEN_HOLDOUT_START
from darkforest_one.judgment import metrics_primitives
from darkforest_one.judgment.gate import economic_gate_from_metrics

_exact_keys = metrics_primitives.exact_keys
_integer = metrics_primitives.integer
_mapping = metrics_primitives.mapping
_number = metrics_primitives.number
_sha256 = metrics_primitives.sha256_digest
_utc = metrics_primitives.utc
_validate_cohort = metrics_primitives.validate_cohort

METRICS_SCHEMA_VERSION = "judgment-metrics-v1"
ECONOMIC_KEYS = (
    "accepted",
    "accepted_matched_controls",
    "all_candidates",
    "controls",
)
FOLD_KEYS = {
    "mae",
    *ECONOMIC_KEYS,
    "fold_id",
    "train_raw_count",
    "train_count",
    "train_purged_count",
    "calibration_raw_count",
    "calibration_count",
    "calibration_purged_count",
    "test_count",
    "control_count",
    "accepted_count",
    "accepted_control_count",
    "train_start_signal_time",
    "train_end_signal_time",
    "train_max_label_available_time",
    "calibration_start_signal_time",
    "calibration_end_signal_time",
    "calibration_max_label_available_time",
    "test_start_signal_time",
    "test_end_signal_time",
    "best_iteration",
    "model_sha256",
}
OVERALL_KEYS = {
    "mae",
    *ECONOMIC_KEYS,
    "fold_count",
    "prediction_count",
    "accepted_count",
    "control_count",
    "accepted_control_count",
}
TOP_LEVEL_KEYS = {
    "schema_version",
    "protocol_version",
    "label_version",
    "model_version",
    "as_of",
    "development_cutoff",
    "feature_columns",
    "threshold",
    "split",
    "costs",
    "censored_pair_count",
    "folds",
    "overall",
    "gate",
}


def validate_metrics(metrics: dict[str, Any]) -> None:
    _exact_keys(metrics, TOP_LEVEL_KEYS, "judgment metrics")
    if metrics["schema_version"] != METRICS_SCHEMA_VERSION:
        raise ValueError("unsupported judgment metrics schema_version")
    for key in ("protocol_version", "label_version", "model_version"):
        if not isinstance(metrics[key], str) or not metrics[key]:
            raise ValueError(f"judgment metrics {key} must be non-empty")
    as_of = _utc("as_of", metrics["as_of"])
    cutoff = _utc("development_cutoff", metrics["development_cutoff"])
    if as_of > cutoff or cutoff > FROZEN_HOLDOUT_START:
        raise ValueError("judgment metrics development range consumes frozen holdout")
    features = metrics["feature_columns"]
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(value, str) and value for value in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("judgment metrics feature_columns must be non-empty and unique")
    _number(metrics, "threshold")
    _integer(metrics, "censored_pair_count")
    split = _mapping(metrics, "split")
    _validate_split(split)
    costs = _mapping(metrics, "costs")
    _validate_costs(costs)

    folds = metrics["folds"]
    if not isinstance(folds, list) or not folds:
        raise ValueError("judgment metrics must contain at least one fold")
    for fold_id, fold in enumerate(folds):
        if not isinstance(fold, dict):
            raise ValueError("judgment metric folds must be objects")
        _validate_fold(fold, fold_id=fold_id, split=split)
    overall = _mapping(metrics, "overall")
    _validate_overall(overall, folds=folds)
    expected_gate = economic_gate_from_metrics(folds, overall)
    if metrics["gate"] != expected_gate:
        raise ValueError("judgment economic gate does not match cohort metrics")
    json.dumps(metrics, allow_nan=False)


def _validate_split(split: dict[str, Any]) -> None:
    keys = {
        "min_train_samples",
        "calibration_samples",
        "test_samples",
        "step_samples",
        "purge_crossing_labels",
    }
    _exact_keys(split, keys, "judgment split")
    for key in keys - {"purge_crossing_labels"}:
        _integer(split, key, minimum=1)
    if split["purge_crossing_labels"] is not True:
        raise ValueError("judgment split must purge crossing labels")
    if split["step_samples"] < split["test_samples"]:
        raise ValueError("judgment split step cannot overlap test windows")


def _validate_costs(costs: dict[str, Any]) -> None:
    _exact_keys(
        costs,
        {"fee_bps_round_trip", "slippage_bps_round_trip"},
        "judgment costs",
    )
    for key in costs:
        if _number(costs, key) < 0.0:
            raise ValueError("judgment costs cannot be negative")


def _validate_fold(fold: dict[str, Any], *, fold_id: int, split: dict[str, Any]) -> None:
    _exact_keys(fold, FOLD_KEYS, f"judgment fold {fold_id}")
    if _integer(fold, "fold_id") != fold_id:
        raise ValueError("judgment fold IDs must be contiguous")
    for key in (
        "train_raw_count",
        "train_count",
        "train_purged_count",
        "calibration_raw_count",
        "calibration_count",
        "calibration_purged_count",
        "test_count",
        "control_count",
        "accepted_count",
        "accepted_control_count",
    ):
        _integer(fold, key)
    if fold["train_raw_count"] != fold["train_count"] + fold["train_purged_count"]:
        raise ValueError("judgment fold train counts do not reconcile")
    if fold["calibration_raw_count"] != (
        fold["calibration_count"] + fold["calibration_purged_count"]
    ):
        raise ValueError("judgment fold calibration counts do not reconcile")
    if fold["train_count"] < split["min_train_samples"]:
        raise ValueError("judgment fold train count is below the effective minimum")
    if fold["calibration_count"] < split["calibration_samples"]:
        raise ValueError("judgment fold calibration count is below the effective minimum")
    if fold["test_count"] != split["test_samples"]:
        raise ValueError("judgment fold test count does not match protocol")
    _validate_economic_counts(fold)
    _number(fold, "mae", minimum=0.0)
    _integer(fold, "best_iteration", minimum=1)
    model_hash = fold["model_sha256"]
    if not isinstance(model_hash, str) or not _sha256(model_hash):
        raise ValueError("judgment fold model_sha256 is invalid")
    times = [_utc(key, fold[key]) for key in _FOLD_TIME_KEYS]
    if not (
        times[0] <= times[1] < times[3] <= times[4] < times[6] <= times[7]
        and times[2] <= times[3]
        and times[5] <= times[6]
    ):
        raise ValueError("judgment fold timestamps violate causal boundaries")


_FOLD_TIME_KEYS = (
    "train_start_signal_time",
    "train_end_signal_time",
    "train_max_label_available_time",
    "calibration_start_signal_time",
    "calibration_end_signal_time",
    "calibration_max_label_available_time",
    "test_start_signal_time",
    "test_end_signal_time",
)


def _validate_overall(overall: dict[str, Any], *, folds: list[dict[str, Any]]) -> None:
    _exact_keys(overall, OVERALL_KEYS, "judgment overall metrics")
    for key in (
        "fold_count",
        "prediction_count",
        "accepted_count",
        "control_count",
        "accepted_control_count",
    ):
        _integer(overall, key)
    if overall["fold_count"] != len(folds):
        raise ValueError("judgment overall fold_count does not match folds")
    if overall["prediction_count"] != sum(int(fold["test_count"]) for fold in folds):
        raise ValueError("judgment overall prediction_count does not match folds")
    if overall["accepted_count"] != sum(int(fold["accepted_count"]) for fold in folds):
        raise ValueError("judgment overall accepted_count does not match folds")
    _validate_economic_counts(overall)
    _number(overall, "mae", minimum=0.0)


def _validate_economic_counts(metrics: dict[str, Any]) -> None:
    for key in ECONOMIC_KEYS:
        cohort = _mapping(metrics, key)
        _validate_cohort(cohort, name=key)
    candidate_count = int(metrics["all_candidates"]["count"])
    accepted_count = int(metrics["accepted"]["count"])
    control_count = int(metrics["controls"]["count"])
    accepted_control_count = int(metrics["accepted_matched_controls"]["count"])
    expected_candidate_count = int(
        metrics["test_count"]
        if "test_count" in metrics
        else metrics["prediction_count"]
    )
    if not (
        candidate_count == expected_candidate_count
        and control_count == int(metrics["control_count"])
        and accepted_count == int(metrics["accepted_count"])
        and accepted_control_count == int(metrics["accepted_control_count"])
        and accepted_count == accepted_control_count
    ):
        raise ValueError("judgment economic cohort counts do not reconcile")
