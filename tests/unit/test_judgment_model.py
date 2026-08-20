from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from statistics import median

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from darkforest_one.judgment.evaluation import prediction_metrics
from darkforest_one.judgment.walk_forward import (
    InsufficientSamplesError,
    WalkForwardConfig,
    run_walk_forward,
)

FEATURE_COLUMNS = ("feature_a", "feature_b")


def labeled_frame(candidate_count: int = 26) -> pd.DataFrame:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    records: list[dict[str, object]] = []
    for index in range(candidate_count):
        candidate_id = f"candidate-{index:03d}"
        control_id = f"control-{index:03d}"
        signal_time = start + timedelta(hours=index)
        feature_a = float(np.sin(index / 3.0))
        feature_b = float((index % 7) / 7.0)
        net_return = 0.012 * feature_a - 0.004 * feature_b
        common = {
            "candidate_id": candidate_id,
            "control_id": control_id,
            "candidate_signal_time": signal_time,
            "gross_return": net_return + 0.0012,
            "fee_return": 0.0008,
            "slippage_return": 0.0004,
        }
        records.append(
            {
                **common,
                "sample_id": candidate_id,
                "sample_kind": "candidate",
                "signal_time": signal_time,
                "exit_time": signal_time + timedelta(minutes=30),
                "label_available_time": signal_time + timedelta(minutes=30),
                "feature_a": feature_a,
                "feature_b": feature_b,
                "net_return": net_return,
            }
        )
        control_net_return = -0.003 + 0.001 * feature_b
        records.append(
            {
                **common,
                "sample_id": f"pair-{index:03d}",
                "sample_kind": "control",
                "signal_time": signal_time + timedelta(minutes=5),
                "exit_time": signal_time + timedelta(minutes=35),
                "label_available_time": signal_time + timedelta(minutes=35),
                "feature_a": 10_000.0 + index,
                "feature_b": -10_000.0 - index,
                "gross_return": control_net_return + 0.0012,
                "net_return": control_net_return,
            }
        )
    return pd.DataFrame.from_records(records)


def config(*, threshold: float = 0.0) -> WalkForwardConfig:
    return WalkForwardConfig(
        min_train_samples=10,
        calibration_samples=4,
        test_samples=4,
        step_samples=4,
        random_seed=1729,
        n_estimators=30,
        learning_rate=0.05,
        num_leaves=7,
        max_depth=3,
        min_child_samples=2,
        early_stopping_rounds=5,
        threshold=threshold,
    )


def test_walk_forward_is_deterministic_and_candidate_only() -> None:
    frame = labeled_frame()

    first = run_walk_forward(frame, feature_columns=FEATURE_COLUMNS, config=config())
    repeated = run_walk_forward(frame, feature_columns=FEATURE_COLUMNS, config=config())

    pdt.assert_frame_equal(first.predictions, repeated.predictions)
    assert first.folds == repeated.folds
    assert first.overall_metrics == repeated.overall_metrics
    assert [model.model_sha256 for model in first.models] == [
        model.model_sha256 for model in repeated.models
    ]
    assert first.final_model.model_sha256 == repeated.final_model.model_sha256
    assert first.final_model.feature_columns == FEATURE_COLUMNS
    assert first.final_model.best_iteration >= 1
    assert first.final_model.best_iteration == max(
        1, int(median(model.best_iteration for model in first.models))
    )
    json.dumps(first.folds, allow_nan=False)
    json.dumps(first.overall_metrics, allow_nan=False)

    assert set(first.predictions["sample_kind"]) == {"candidate"}
    assert {
        "sample_id",
        "candidate_id",
        "control_id",
        "signal_time",
        "fold_id",
        "expected_net_return",
        "threshold",
        "accepted",
        "actual_net_return",
    }.issubset(first.predictions.columns)
    expected_order = first.predictions.sort_values(
        ["fold_id", "signal_time"], kind="stable"
    ).reset_index(drop=True)
    pdt.assert_frame_equal(first.predictions, expected_order)
    assert all(fold["control_count"] == fold["test_count"] for fold in first.folds)
    assert all(
        fold["accepted_control_count"] == fold["accepted_count"]
        for fold in first.folds
    )


def test_accepted_metrics_use_only_their_own_matched_controls() -> None:
    predictions = pd.DataFrame(
        {
            "candidate_id": ["candidate-a", "candidate-b"],
            "actual_net_return": [0.02, -0.01],
            "expected_net_return": [0.01, -0.01],
            "accepted": [True, False],
            "gross_return": [0.0212, -0.0088],
            "fee_return": [0.0008, 0.0008],
            "slippage_return": [0.0004, 0.0004],
        }
    )
    controls = pd.DataFrame(
        {
            "candidate_id": ["candidate-a", "candidate-b"],
            "gross_return": [-0.0188, 0.1012],
            "fee_return": [0.0008, 0.0008],
            "slippage_return": [0.0004, 0.0004],
            "net_return": [-0.02, 0.10],
        }
    )

    metrics = prediction_metrics(predictions, controls)

    assert metrics["accepted"]["count"] == 1
    assert metrics["accepted_matched_controls"]["count"] == 1
    assert metrics["accepted_matched_controls"]["net_return_mean"] == pytest.approx(
        -0.02
    )
    assert metrics["controls"]["net_return_mean"] == pytest.approx(0.04)


def test_controls_never_influence_training_or_predictions() -> None:
    original = labeled_frame()
    tampered = original.copy()
    control_mask = tampered["sample_kind"] == "control"
    tampered.loc[control_mask, "feature_a"] = -1_000_000.0
    tampered.loc[control_mask, "feature_b"] = 1_000_000.0
    tampered.loc[control_mask, "net_return"] = 100.0
    tampered.loc[control_mask, "gross_return"] = 100.0012

    before = run_walk_forward(original, feature_columns=FEATURE_COLUMNS, config=config())
    after = run_walk_forward(tampered, feature_columns=FEATURE_COLUMNS, config=config())

    pdt.assert_frame_equal(before.predictions, after.predictions)
    assert [model.model_sha256 for model in before.models] == [
        model.model_sha256 for model in after.models
    ]
    assert before.final_model.model_sha256 == after.final_model.model_sha256
    assert before.overall_metrics["controls"] != after.overall_metrics["controls"]


def test_input_order_does_not_change_time_sorted_evaluation() -> None:
    ordered = labeled_frame()
    shuffled = ordered.sample(frac=1.0, random_state=41).reset_index(drop=True)

    before = run_walk_forward(ordered, feature_columns=FEATURE_COLUMNS, config=config())
    after = run_walk_forward(shuffled, feature_columns=FEATURE_COLUMNS, config=config())

    pdt.assert_frame_equal(before.predictions, after.predictions)
    assert before.folds == after.folds
    assert before.final_model.model_sha256 == after.final_model.model_sha256


def test_partition_boundaries_shift_until_effective_sample_minimums_hold() -> None:
    frame = labeled_frame()
    calibration_boundary = datetime(2024, 1, 1, 10, tzinfo=UTC)
    test_boundary = datetime(2024, 1, 1, 14, tzinfo=UTC)
    frame.loc[
        (frame["sample_kind"] == "candidate") & (frame["candidate_id"] == "candidate-009"),
        "label_available_time",
    ] = calibration_boundary + timedelta(minutes=1)
    frame.loc[
        (frame["sample_kind"] == "candidate") & (frame["candidate_id"] == "candidate-013"),
        "label_available_time",
    ] = test_boundary + timedelta(minutes=1)

    result = run_walk_forward(frame, feature_columns=FEATURE_COLUMNS, config=config())
    first_fold = result.folds[0]

    assert first_fold["train_count"] >= 10
    assert first_fold["calibration_count"] >= 4
    assert first_fold["train_raw_count"] == (
        first_fold["train_count"] + first_fold["train_purged_count"]
    )
    assert first_fold["calibration_raw_count"] == (
        first_fold["calibration_count"] + first_fold["calibration_purged_count"]
    )
    assert first_fold["test_start_signal_time"] == (
        test_boundary + timedelta(hours=1)
    ).isoformat()
    assert first_fold["train_max_label_available_time"] <= (
        first_fold["calibration_start_signal_time"]
    )
    assert first_fold["calibration_max_label_available_time"] <= (
        first_fold["test_start_signal_time"]
    )


def test_delayed_label_availability_is_purged_even_after_earlier_exit() -> None:
    frame = labeled_frame()
    calibration_boundary = datetime(2024, 1, 1, 10, tzinfo=UTC)
    mask = (frame["sample_kind"] == "candidate") & (
        frame["candidate_id"] == "candidate-009"
    )
    frame.loc[mask, "exit_time"] = calibration_boundary - timedelta(minutes=1)
    frame.loc[mask, "label_available_time"] = calibration_boundary + timedelta(minutes=1)

    result = run_walk_forward(frame, feature_columns=FEATURE_COLUMNS, config=config())

    assert result.folds[0]["train_count"] >= 10
    assert result.folds[0]["calibration_count"] >= 4
    assert result.folds[0]["test_start_signal_time"] == (
        calibration_boundary + timedelta(hours=5)
    ).isoformat()


def test_nearly_all_delayed_labels_fail_instead_of_training_on_one_sample() -> None:
    frame = labeled_frame(candidate_count=18)
    candidate_mask = frame["sample_kind"] == "candidate"
    frame.loc[candidate_mask, "label_available_time"] = datetime(
        2025, 1, 1, tzinfo=UTC
    )

    with pytest.raises(InsufficientSamplesError, match="sample minimums"):
        run_walk_forward(frame, feature_columns=FEATURE_COLUMNS, config=config())


def test_zero_accepted_is_explicit_and_json_safe() -> None:
    result = run_walk_forward(
        labeled_frame(),
        feature_columns=FEATURE_COLUMNS,
        config=config(threshold=1_000_000.0),
    )

    assert not result.predictions["accepted"].any()
    assert result.overall_metrics["accepted"]["count"] == 0
    assert result.overall_metrics["accepted"]["net_return_mean"] is None
    assert result.overall_metrics["accepted"]["net_return_sum"] == 0.0


def test_insufficient_candidate_samples_fails_clearly() -> None:
    with pytest.raises(InsufficientSamplesError, match="need at least 18 candidate samples"):
        run_walk_forward(
            labeled_frame(candidate_count=17),
            feature_columns=FEATURE_COLUMNS,
            config=config(),
        )


def test_non_finite_candidate_feature_fails_before_training() -> None:
    frame = labeled_frame()
    frame.loc[
        (frame["sample_kind"] == "candidate") & (frame["candidate_id"] == "candidate-003"),
        "feature_a",
    ] = np.nan

    with pytest.raises(ValueError, match="candidate feature values must be finite"):
        run_walk_forward(frame, feature_columns=FEATURE_COLUMNS, config=config())


def test_overlapping_oos_windows_are_rejected() -> None:
    with pytest.raises(ValueError, match="step_samples must be at least test_samples"):
        WalkForwardConfig(
            min_train_samples=10,
            calibration_samples=4,
            test_samples=4,
            step_samples=3,
            random_seed=1729,
            n_estimators=30,
            learning_rate=0.05,
            num_leaves=7,
            max_depth=3,
            min_child_samples=2,
            early_stopping_rounds=5,
        )
