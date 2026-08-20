from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import lightgbm as lgb
import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class LightGbmRegressorConfig:
    random_seed: int
    n_estimators: int
    learning_rate: float
    num_leaves: int
    max_depth: int
    min_child_samples: int
    early_stopping_rounds: int

    def validate(self) -> None:
        if not 0 <= self.random_seed <= 4_294_967_295:
            raise ValueError("random_seed must fit in an unsigned 32-bit integer")
        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be positive")
        if not isfinite(self.learning_rate) or not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be finite and within (0, 1]")
        if self.num_leaves < 2:
            raise ValueError("num_leaves must be at least 2")
        if not 1 <= self.max_depth <= 31:
            raise ValueError("max_depth must be within [1, 31]")
        if self.num_leaves > 2**self.max_depth:
            raise ValueError("num_leaves cannot exceed the capacity of max_depth")
        if self.min_child_samples <= 0:
            raise ValueError("min_child_samples must be positive")
        if not 0 < self.early_stopping_rounds < self.n_estimators:
            raise ValueError("early_stopping_rounds must be within (0, n_estimators)")


@dataclass(frozen=True, slots=True)
class TrainedRegressor:
    model_text: str
    model_sha256: str
    best_iteration: int
    feature_columns: tuple[str, ...]

    @property
    def iteration(self) -> int:
        return self.best_iteration

    def validate(self) -> None:
        if not self.model_text:
            raise ValueError("model_text cannot be empty")
        expected_hash = sha256(self.model_text.encode("utf-8")).hexdigest()
        if self.model_sha256 != expected_hash:
            raise ValueError("model_sha256 does not match model_text")
        if self.best_iteration <= 0:
            raise ValueError("best_iteration must be positive")
        if not self.feature_columns or len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("feature_columns must be non-empty and unique")
        try:
            booster = lgb.Booster(model_str=self.model_text)
        except (lgb.basic.LightGBMError, ValueError) as exc:
            raise ValueError("model_text is not a loadable LightGBM model") from exc
        if tuple(booster.feature_name()) != self.feature_columns:
            raise ValueError("LightGBM model feature names do not match feature_columns")
        if booster.num_trees() != self.best_iteration:
            raise ValueError("LightGBM model tree count does not match best_iteration")


def _validate_training_frame(
    frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    name: str,
) -> None:
    required = {*feature_columns, "net_return"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} columns are missing: {missing}")
    if frame.empty:
        raise ValueError(f"{name} cannot be empty")
    features = frame.loc[:, list(feature_columns)].to_numpy(dtype="float64")
    targets = frame["net_return"].to_numpy(dtype="float64")
    if not np.isfinite(features).all():
        raise ValueError(f"{name} feature values must be finite")
    if not np.isfinite(targets).all():
        raise ValueError(f"{name} target values must be finite")


def _regressor(
    config: LightGbmRegressorConfig,
    *,
    n_estimators: int,
) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression",
        boosting_type="gbdt",
        n_estimators=n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        max_depth=config.max_depth,
        min_child_samples=config.min_child_samples,
        random_state=config.random_seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbosity=-1,
        bagging_seed=config.random_seed,
        feature_fraction_seed=config.random_seed,
        data_random_seed=config.random_seed,
    )


def _artifact(
    booster: lgb.Booster,
    *,
    best_iteration: int,
    feature_columns: tuple[str, ...],
) -> TrainedRegressor:
    iteration = max(1, min(int(best_iteration), booster.num_trees()))
    model_text = booster.model_to_string(num_iteration=iteration)
    artifact = TrainedRegressor(
        model_text=model_text,
        model_sha256=sha256(model_text.encode("utf-8")).hexdigest(),
        best_iteration=iteration,
        feature_columns=feature_columns,
    )
    artifact.validate()
    return artifact


def train_regressor(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    config: LightGbmRegressorConfig,
) -> TrainedRegressor:
    config.validate()
    frozen_features = tuple(feature_columns)
    _validate_feature_columns(frozen_features)
    _validate_training_frame(train, feature_columns=frozen_features, name="train")
    _validate_training_frame(
        calibration,
        feature_columns=frozen_features,
        name="calibration",
    )

    estimator = _regressor(config, n_estimators=config.n_estimators)
    estimator.fit(
        train.loc[:, list(frozen_features)],
        train["net_return"],
        eval_X=calibration.loc[:, list(frozen_features)],
        eval_y=calibration["net_return"],
        eval_metric="l1",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=config.early_stopping_rounds,
                verbose=False,
            )
        ],
    )
    if estimator.booster_ is None:
        raise RuntimeError("LightGBM did not produce a fitted booster")
    best_iteration = estimator.best_iteration_ or config.n_estimators
    return _artifact(
        estimator.booster_,
        best_iteration=int(best_iteration),
        feature_columns=frozen_features,
    )


def train_final_regressor(
    train: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    config: LightGbmRegressorConfig,
    iteration: int,
) -> TrainedRegressor:
    config.validate()
    frozen_features = tuple(feature_columns)
    _validate_feature_columns(frozen_features)
    _validate_training_frame(train, feature_columns=frozen_features, name="final train")
    if iteration <= 0:
        raise ValueError("final model iteration must be positive")

    estimator = _regressor(config, n_estimators=iteration)
    estimator.fit(
        train.loc[:, list(frozen_features)],
        train["net_return"],
    )
    if estimator.booster_ is None:
        raise RuntimeError("LightGBM did not produce a fitted final booster")
    return _artifact(
        estimator.booster_,
        best_iteration=iteration,
        feature_columns=frozen_features,
    )


def predict_regressor(model: TrainedRegressor, frame: pd.DataFrame) -> np.ndarray:
    model.validate()
    missing = sorted(set(model.feature_columns).difference(frame.columns))
    if missing:
        raise ValueError(f"prediction feature columns are missing: {missing}")
    features = frame.loc[:, list(model.feature_columns)].to_numpy(dtype="float64")
    if not np.isfinite(features).all():
        raise ValueError("prediction feature values must be finite")
    booster = lgb.Booster(model_str=model.model_text)
    raw = booster.predict(
        frame.loc[:, list(model.feature_columns)],
        num_iteration=model.best_iteration,
    )
    predictions = np.asarray(raw, dtype="float64")
    if predictions.ndim != 1 or len(predictions) != len(frame):
        raise RuntimeError("LightGBM returned an unexpected prediction shape")
    if not np.isfinite(predictions).all():
        raise RuntimeError("LightGBM returned non-finite predictions")
    return predictions


def _validate_feature_columns(feature_columns: tuple[str, ...]) -> None:
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns must be non-empty and unique")
    if any(not column for column in feature_columns):
        raise ValueError("feature_columns cannot contain empty names")
