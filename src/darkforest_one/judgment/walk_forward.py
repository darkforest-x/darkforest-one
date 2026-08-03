from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median

import pandas as pd

from darkforest_one.judgment.evaluation import JsonObject, prediction_metrics
from darkforest_one.judgment.model import (
    LightGbmRegressorConfig,
    TrainedRegressor,
    predict_regressor,
    train_final_regressor,
    train_regressor,
)
from darkforest_one.judgment.walk_forward_data import (
    causal_partitions,
    iso_timestamp,
    matched_controls,
    prediction_frame,
    prepare_labels,
    timestamp,
    validate_unique_oos_predictions,
)


class InsufficientSamplesError(ValueError):
    """Raised when no causal train/calibration/test fold can be constructed."""


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    min_train_samples: int
    calibration_samples: int
    test_samples: int
    step_samples: int
    random_seed: int
    n_estimators: int
    learning_rate: float
    num_leaves: int
    max_depth: int
    min_child_samples: int
    early_stopping_rounds: int
    threshold: float = 0.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        counts = {
            "min_train_samples": self.min_train_samples,
            "calibration_samples": self.calibration_samples,
            "test_samples": self.test_samples,
            "step_samples": self.step_samples,
        }
        for name, value in counts.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.step_samples < self.test_samples:
            raise ValueError(
                "step_samples must be at least test_samples to keep OOS predictions unique"
            )
        if not isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        self.model_config().validate()

    def model_config(self) -> LightGbmRegressorConfig:
        return LightGbmRegressorConfig(
            random_seed=self.random_seed,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            early_stopping_rounds=self.early_stopping_rounds,
        )


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    predictions: pd.DataFrame
    folds: list[JsonObject]
    overall_metrics: JsonObject
    models: tuple[TrainedRegressor, ...]
    final_model: TrainedRegressor

    @property
    def fold_models(self) -> tuple[TrainedRegressor, ...]:
        return self.models


def run_walk_forward(
    label_frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    config: WalkForwardConfig,
) -> WalkForwardResult:
    """Run deterministic expanding-window OOS evaluation.

    Only candidate rows enter LightGBM. Each test candidate's matched control is
    selected by ``candidate_id`` and used solely as an economic baseline.
    """

    config.validate()
    frozen_features = tuple(feature_columns)
    prepared = prepare_labels(label_frame, feature_columns=frozen_features)
    candidates = prepared.candidates
    controls_by_candidate = prepared.controls_by_candidate
    minimum = config.min_train_samples + config.calibration_samples + config.test_samples
    if len(candidates) < minimum:
        raise InsufficientSamplesError(
            f"need at least {minimum} candidate samples for one walk-forward fold; "
            f"received {len(candidates)}"
        )

    prediction_frames: list[pd.DataFrame] = []
    control_frames: list[pd.DataFrame] = []
    fold_metrics: list[JsonObject] = []
    fold_models: list[TrainedRegressor] = []
    model_config = config.model_config()

    fold_id = 0
    test_start_index = config.min_train_samples + config.calibration_samples
    while test_start_index + config.test_samples <= len(candidates):
        partitions = causal_partitions(
            candidates,
            test_start_index=test_start_index,
            min_train_samples=config.min_train_samples,
            calibration_samples=config.calibration_samples,
            test_samples=config.test_samples,
        )
        if partitions is None:
            test_start_index += 1
            continue
        raw_train = partitions.raw_train
        train = partitions.train
        raw_calibration = partitions.raw_calibration
        calibration = partitions.calibration
        test = partitions.test
        calibration_start = timestamp(raw_calibration.iloc[0]["signal_time"])
        test_start = timestamp(test.iloc[0]["signal_time"])

        model = train_regressor(
            train,
            calibration,
            feature_columns=frozen_features,
            config=model_config,
        )
        predictions = prediction_frame(
            test,
            expected_net_return=predict_regressor(model, test),
            fold_id=fold_id,
            threshold=config.threshold,
        )
        controls = matched_controls(
            controls_by_candidate,
            candidate_ids=test["candidate_id"].astype(str).tolist(),
        )
        metrics = prediction_metrics(predictions, controls)
        metrics.update(
            {
                "fold_id": fold_id,
                "train_raw_count": int(len(raw_train)),
                "train_count": int(len(train)),
                "train_purged_count": int(len(raw_train) - len(train)),
                "calibration_raw_count": int(len(raw_calibration)),
                "calibration_count": int(len(calibration)),
                "calibration_purged_count": int(len(raw_calibration) - len(calibration)),
                "test_count": int(len(test)),
                "control_count": int(len(controls)),
                "accepted_count": int(predictions["accepted"].sum()),
                "accepted_control_count": int(predictions["accepted"].sum()),
                "train_start_signal_time": iso_timestamp(raw_train.iloc[0]["signal_time"]),
                "train_end_signal_time": iso_timestamp(raw_train.iloc[-1]["signal_time"]),
                "train_max_label_available_time": iso_timestamp(
                    train["label_available_time"].max()
                ),
                "calibration_start_signal_time": calibration_start.isoformat(),
                "calibration_end_signal_time": iso_timestamp(
                    raw_calibration.iloc[-1]["signal_time"]
                ),
                "calibration_max_label_available_time": iso_timestamp(
                    calibration["label_available_time"].max()
                ),
                "test_start_signal_time": test_start.isoformat(),
                "test_end_signal_time": iso_timestamp(test.iloc[-1]["signal_time"]),
                "best_iteration": model.best_iteration,
                "model_sha256": model.model_sha256,
            }
        )
        prediction_frames.append(predictions)
        control_frames.append(controls)
        fold_metrics.append(metrics)
        fold_models.append(model)

        fold_id += 1
        test_start_index += config.step_samples

    if not prediction_frames:
        raise InsufficientSamplesError(
            "no causal fold retains the configured train/calibration sample minimums"
        )

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    all_predictions = all_predictions.sort_values(
        ["fold_id", "signal_time"],
        kind="stable",
    ).reset_index(drop=True)
    validate_unique_oos_predictions(all_predictions)
    all_controls = pd.concat(control_frames, ignore_index=True)
    overall = prediction_metrics(all_predictions, all_controls)
    overall.update(
        {
            "fold_count": int(len(fold_metrics)),
            "prediction_count": int(len(all_predictions)),
            "accepted_count": int(all_predictions["accepted"].sum()),
            "control_count": int(len(all_controls)),
            "accepted_control_count": int(all_predictions["accepted"].sum()),
        }
    )

    final_iteration = max(
        1,
        int(median(model.best_iteration for model in fold_models)),
    )
    final_model = train_final_regressor(
        candidates,
        feature_columns=frozen_features,
        config=model_config,
        iteration=final_iteration,
    )
    return WalkForwardResult(
        predictions=all_predictions,
        folds=fold_metrics,
        overall_metrics=overall,
        models=tuple(fold_models),
        final_model=final_model,
    )
