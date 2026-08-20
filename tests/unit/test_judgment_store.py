from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import darkforest_one.judgment.store as store_module
from darkforest_one.candidate.schema import candidate_frame_from_records
from darkforest_one.domain.bar import Bar
from darkforest_one.judgment.evaluation import prediction_metrics
from darkforest_one.judgment.gate import economic_gate_from_metrics
from darkforest_one.judgment.labels import FixedProtocolLabeler
from darkforest_one.judgment.model import (
    LightGbmRegressorConfig,
    TrainedRegressor,
    train_final_regressor,
)
from darkforest_one.judgment.store import JudgmentArtifactStore

START = datetime(2024, 1, 1, tzinfo=UTC)
FEATURES = (
    "ma_bandwidth_atr",
    "volatility_percentile",
    "normalized_atr14",
    "price_distance_to_ma_center",
    "candidate_confidence",
)


def bars() -> tuple[Bar, ...]:
    return tuple(
        Bar(
            symbol="ETH-USDT-SWAP",
            timeframe="15m",
            open_time=START + timedelta(minutes=15 * index),
            close_time=START + timedelta(minutes=15 * (index + 1)),
            available_time=START + timedelta(minutes=15 * (index + 1)),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=10.0,
        )
        for index in range(5)
    )


def candidate_samples(source: tuple[Bar, ...]) -> pd.DataFrame:
    candidate_signal = source[0].available_time

    def record(*, kind: str, source_index: int) -> dict[str, Any]:
        bar = source[source_index]
        is_candidate = kind == "candidate"
        return {
            "sample_id": "candidate-1" if is_candidate else "control-sample-1",
            "candidate_id": "candidate-1",
            "control_id": "control-1",
            "sample_kind": kind,
            "protocol_version": "df1-eth-15m-short-v1",
            "symbol": bar.symbol,
            "timeframe": bar.timeframe,
            "side": "short",
            "candidate_source": "ma_density_rule",
            "candidate_source_version": "ma-density-v1",
            "signal_time": bar.available_time,
            "candidate_signal_time": candidate_signal,
            "bar_open_time": bar.open_time,
            "bar_close_time": bar.close_time,
            "bar_available_time": bar.available_time,
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "volume": bar.volume,
            "sma20": 100.0,
            "sma60": 100.1,
            "sma120": 99.9,
            "ema20": 100.0,
            "ema60": 100.1,
            "ema120": 99.9,
            "atr14": 10.0,
            "normalized_atr14": 0.1,
            "ma_bandwidth": 0.2 if is_candidate else 5.0,
            "ma_bandwidth_atr": 0.02 if is_candidate else 0.5,
            "ma_center": 100.0,
            "price_distance_to_ma_center": 0.1,
            "volatility_percentile": 0.2,
            "candidate_confidence": 0.8,
            "match_year_month": "2024-01",
            "match_four_hour_block": 0,
            "match_is_weekend": 0,
            "match_volatility_bucket": 1,
            "match_price_distance_sign": 1,
            "control_pool_size": 3,
            "control_time_delta_seconds": 1800,
            "selection_sha256": "0" * 64,
        }

    return candidate_frame_from_records(
        [
            record(kind="candidate", source_index=0),
            record(kind="control", source_index=2),
        ]
    )


def artifact_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], TrainedRegressor]:
    source = bars()
    labels = FixedProtocolLabeler(
        label_version="fixed-next-bar-open-v1",
        stop_atr=2.0,
        target_atr=4.0,
        max_holding_bars=1,
        fee_bps_round_trip=8.0,
        slippage_bps_round_trip=4.0,
    ).build(candidate_samples(source), source)
    candidate = labels.loc[labels["sample_kind"] == "candidate"].iloc[0]
    predictions = pd.DataFrame(
        {
            "sample_id": pd.Series([candidate["sample_id"]], dtype="string"),
            "candidate_id": pd.Series([candidate["candidate_id"]], dtype="string"),
            "control_id": pd.Series([candidate["control_id"]], dtype="string"),
            "sample_kind": pd.Series(["candidate"], dtype="string"),
            "signal_time": pd.to_datetime([candidate["signal_time"]], utc=True),
            "fold_id": pd.Series([0], dtype="int64"),
            "expected_net_return": pd.Series([-0.01], dtype="float64"),
            "threshold": pd.Series([0.0], dtype="float64"),
            "accepted": pd.Series([False], dtype="bool"),
            "actual_net_return": pd.Series(
                [candidate["net_return"]], dtype="float64"
            ),
            "gross_return": pd.Series([candidate["gross_return"]], dtype="float64"),
            "fee_return": pd.Series([candidate["fee_return"]], dtype="float64"),
            "slippage_return": pd.Series(
                [candidate["slippage_return"]], dtype="float64"
            ),
        }
    )
    control = labels.loc[labels["sample_kind"] == "control"].copy()
    economics = prediction_metrics(predictions, control)
    model = train_final_regressor(
        labels.loc[labels["sample_kind"] == "candidate"],
        feature_columns=FEATURES,
        config=LightGbmRegressorConfig(
            random_seed=1729,
            n_estimators=2,
            learning_rate=0.05,
            num_leaves=2,
            max_depth=1,
            min_child_samples=1,
            early_stopping_rounds=1,
        ),
        iteration=1,
    )
    fold = {
        **economics,
        "fold_id": 0,
        "train_raw_count": 1,
        "train_count": 1,
        "train_purged_count": 0,
        "calibration_raw_count": 1,
        "calibration_count": 1,
        "calibration_purged_count": 0,
        "test_count": 1,
        "control_count": 1,
        "accepted_count": 0,
        "accepted_control_count": 0,
        "train_start_signal_time": "2023-01-01T00:00:00+00:00",
        "train_end_signal_time": "2023-01-01T00:00:00+00:00",
        "train_max_label_available_time": "2023-01-01T00:15:00+00:00",
        "calibration_start_signal_time": "2023-01-01T01:00:00+00:00",
        "calibration_end_signal_time": "2023-01-01T01:00:00+00:00",
        "calibration_max_label_available_time": "2023-01-01T01:15:00+00:00",
        "test_start_signal_time": candidate["signal_time"].isoformat(),
        "test_end_signal_time": candidate["signal_time"].isoformat(),
        "best_iteration": model.best_iteration,
        "model_sha256": model.model_sha256,
    }
    overall = {
        **economics,
        "fold_count": 1,
        "prediction_count": 1,
        "accepted_count": 0,
        "control_count": 1,
        "accepted_control_count": 0,
    }
    metrics = {
        "schema_version": "judgment-metrics-v1",
        "protocol_version": "df1-eth-15m-short-v1",
        "label_version": "fixed-next-bar-open-v1",
        "model_version": "lgbm-net-return-v1",
        "as_of": "2026-05-04T00:00:00+00:00",
        "development_cutoff": "2026-05-04T00:00:00+00:00",
        "feature_columns": list(FEATURES),
        "threshold": 0.0,
        "split": {
            "min_train_samples": 1,
            "calibration_samples": 1,
            "test_samples": 1,
            "step_samples": 1,
            "purge_crossing_labels": True,
        },
        "costs": {
            "fee_bps_round_trip": 8.0,
            "slippage_bps_round_trip": 4.0,
        },
        "censored_pair_count": 0,
        "folds": [fold],
        "overall": overall,
        "gate": economic_gate_from_metrics([fold], overall),
    }
    return labels, predictions, metrics, model


def manifest_values() -> dict[str, Any]:
    digest = "a" * 64
    return {
        "protocol_version": "df1-eth-15m-short-v1",
        "label_version": "fixed-next-bar-open-v1",
        "model_version": "lgbm-net-return-v1",
        "strategy_version": "fixed-policy-v1",
        "exchange": "okx",
        "symbol": "ETH-USDT-SWAP",
        "timeframe": "15m",
        "side": "short",
        "threshold": 0.0,
        "stop_atr": 2.0,
        "target_atr": 4.0,
        "max_holding_bars": 1,
        "fee_bps_round_trip": 8.0,
        "slippage_bps_round_trip": 4.0,
        "development_cutoff": "2026-05-04T00:00:00+00:00",
        "censored_pair_count": 0,
        "candidate_content_sha256": digest,
        "candidate_manifest_sha256": digest,
        "candidate_config_sha256": digest,
        "canonical_content_sha256": digest,
        "canonical_parquet_sha256": digest,
        "canonical_config_sha256": digest,
        "judgment_config_sha256": digest,
        "canonical_source_commit": "deadbeef",
        "candidate_source_commit": "cafebabe",
        "source_commit": "feedface",
        "lightgbm_version": "4.7.0",
        "sklearn_version": "1.9.0",
        "as_of": "2026-05-04T00:00:00+00:00",
        "created_at": "2026-08-03T00:00:00+00:00",
    }


def store(tmp_path: Path) -> JudgmentArtifactStore:
    return JudgmentArtifactStore(
        labels_path=tmp_path / "labels.parquet",
        predictions_path=tmp_path / "predictions.parquet",
        metrics_path=tmp_path / "metrics.json",
        model_path=tmp_path / "model.txt",
        manifest_path=tmp_path / "manifest.json",
    )


def test_store_round_trip(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, model = artifact_inputs()

    written = artifact_store.write(
        labels=labels,
        predictions=predictions,
        metrics=metrics,
        model=model,
        manifest_values=manifest_values(),
    )
    loaded = artifact_store.read()

    assert loaded is not None
    assert loaded.manifest == written.manifest
    assert loaded.manifest.label_count == 2
    assert loaded.manifest.prediction_count == 1
    assert loaded.manifest.gate_passed is False


def test_store_detects_tampered_model(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, model = artifact_inputs()
    artifact_store.write(
        labels=labels,
        predictions=predictions,
        metrics=metrics,
        model=model,
        manifest_values=manifest_values(),
    )
    artifact_store.model_path.write_text("tampered\n", encoding="utf-8")

    with pytest.raises(ValueError, match="model SHA-256"):
        artifact_store.read()


def test_store_rejects_censored_count_mismatch(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, model = artifact_inputs()
    values = manifest_values()
    values["censored_pair_count"] = 1

    with pytest.raises(ValueError, match="counts do not match manifest"):
        artifact_store.write(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model=model,
            manifest_values=values,
        )


def test_store_rejects_an_unsupported_positive_gate_claim(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, model = artifact_inputs()
    unsupported = deepcopy(metrics)
    unsupported["gate"]["passed"] = True

    with pytest.raises(ValueError, match="economic gate"):
        artifact_store.write(
            labels=labels,
            predictions=predictions,
            metrics=unsupported,
            model=model,
            manifest_values=manifest_values(),
        )


def test_store_rejects_unloadable_model_text(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, _ = artifact_inputs()
    model_text = "tree\n"
    invalid = TrainedRegressor(
        model_text=model_text,
        model_sha256=sha256(model_text.encode("utf-8")).hexdigest(),
        best_iteration=1,
        feature_columns=FEATURES,
    )

    with pytest.raises(ValueError, match="loadable LightGBM"):
        artifact_store.write(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model=invalid,
            manifest_values=manifest_values(),
        )


def test_store_binds_label_economics_to_manifest(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, model = artifact_inputs()
    values = manifest_values()
    values["stop_atr"] = 3.0
    values["target_atr"] = 5.0
    values["fee_bps_round_trip"] = 999.0

    with pytest.raises(ValueError, match="stop_price|fee_return"):
        artifact_store.write(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model=model,
            manifest_values=values,
        )


def test_store_rejects_labels_available_after_manifest_as_of(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, model = artifact_inputs()
    labels["label_available_time"] = pd.to_datetime(
        ["2026-05-05T00:00:00Z"] * len(labels),
        utc=True,
    )

    with pytest.raises(ValueError, match="beyond manifest as_of"):
        artifact_store.write(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model=model,
            manifest_values=manifest_values(),
        )


def test_store_rolls_back_if_multi_file_publish_is_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_store = store(tmp_path)
    labels, predictions, metrics, model = artifact_inputs()
    original = artifact_store.write(
        labels=labels,
        predictions=predictions,
        metrics=metrics,
        model=model,
        manifest_values=manifest_values(),
    )
    changed_model = train_final_regressor(
        labels.loc[labels["sample_kind"] == "candidate"],
        feature_columns=FEATURES,
        config=LightGbmRegressorConfig(
            random_seed=1729,
            n_estimators=3,
            learning_rate=0.05,
            num_leaves=2,
            max_depth=1,
            min_child_samples=1,
            early_stopping_rounds=1,
        ),
        iteration=2,
    )
    real_replace = store_module.os.replace

    def interrupted_replace(source: str | Path, destination: str | Path) -> None:
        source_path = Path(source)
        if (
            Path(destination) == artifact_store.manifest_path
            and source_path.suffix == ".tmp"
        ):
            raise OSError("injected manifest publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", interrupted_replace)

    with pytest.raises(OSError, match="injected manifest"):
        artifact_store.write(
            labels=labels,
            predictions=predictions,
            metrics=metrics,
            model=changed_model,
            manifest_values=manifest_values(),
        )

    recovered = artifact_store.read()
    assert recovered is not None
    assert recovered.manifest == original.manifest
    assert recovered.model_text == model.model_text


def test_store_rejects_partial_artifact_set(tmp_path: Path) -> None:
    artifact_store = store(tmp_path)
    artifact_store.manifest_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="all exist or all be absent"):
        artifact_store.read()
