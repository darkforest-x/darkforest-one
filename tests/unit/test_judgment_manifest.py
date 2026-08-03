from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from darkforest_one.judgment.artifact_manifest import (
    JUDGMENT_ARTIFACT_SCHEMA_VERSION,
    PREDICTION_SCHEMA_VERSION,
    JudgmentArtifactManifest,
)
from darkforest_one.judgment.labels import LABEL_SCHEMA_VERSION


def manifest() -> JudgmentArtifactManifest:
    digest = "a" * 64
    return JudgmentArtifactManifest(
        schema_version=JUDGMENT_ARTIFACT_SCHEMA_VERSION,
        label_schema_version=LABEL_SCHEMA_VERSION,
        prediction_schema_version=PREDICTION_SCHEMA_VERSION,
        protocol_version="df1-eth-15m-short-v1",
        label_version="fixed-next-bar-open-v1",
        model_version="lgbm-net-return-v1",
        strategy_version="fixed-policy-v1",
        exchange="okx",
        symbol="ETH-USDT-SWAP",
        timeframe="15m",
        side="short",
        feature_columns=("ma_bandwidth_atr", "volatility_percentile"),
        threshold=0.0,
        stop_atr=2.0,
        target_atr=4.0,
        max_holding_bars=48,
        fee_bps_round_trip=8.0,
        slippage_bps_round_trip=4.0,
        development_cutoff="2026-05-04T00:00:00+00:00",
        label_count=20,
        candidate_label_count=10,
        control_label_count=10,
        censored_pair_count=1,
        prediction_count=4,
        accepted_count=2,
        fold_count=1,
        start_signal_time="2025-01-01T00:00:00+00:00",
        end_signal_time="2025-12-01T00:00:00+00:00",
        labels_content_sha256=digest,
        predictions_content_sha256=digest,
        metrics_content_sha256=digest,
        model_content_sha256=digest,
        labels_parquet_sha256=digest,
        predictions_parquet_sha256=digest,
        metrics_sha256=digest,
        model_sha256=digest,
        candidate_content_sha256=digest,
        candidate_manifest_sha256=digest,
        candidate_config_sha256=digest,
        canonical_content_sha256=digest,
        canonical_parquet_sha256=digest,
        canonical_config_sha256=digest,
        judgment_config_sha256=digest,
        canonical_source_commit="deadbeef",
        candidate_source_commit="cafebabe",
        source_commit="feedface",
        lightgbm_version="4.7.0",
        sklearn_version="1.9.0",
        final_model_iteration=12,
        gate_passed=False,
        as_of="2026-05-04T00:00:00+00:00",
        created_at="2026-08-03T00:00:00+00:00",
    )


def test_manifest_round_trips_json_feature_list() -> None:
    original = manifest()
    original.validate()
    raw = asdict(original)
    raw["feature_columns"] = list(original.feature_columns)

    assert JudgmentArtifactManifest.from_dict(raw) == original


def test_manifest_rejects_holdout_consumption() -> None:
    unsafe = replace(manifest(), as_of="2026-05-04T00:15:00+00:00")

    with pytest.raises(ValueError, match="holdout"):
        unsafe.validate()


def test_manifest_rejects_changed_label_schema() -> None:
    invalid = replace(manifest(), label_schema_version="wrong-schema")

    with pytest.raises(ValueError, match="label schema_version"):
        invalid.validate()


def test_manifest_rejects_moved_holdout_cutoff() -> None:
    invalid = replace(
        manifest(),
        development_cutoff="2027-05-04T00:00:00+00:00",
        as_of="2026-06-01T00:00:00+00:00",
    )

    with pytest.raises(ValueError, match="frozen holdout"):
        invalid.validate()


def test_manifest_rejects_unpaired_labels() -> None:
    invalid = replace(manifest(), control_label_count=9)

    with pytest.raises(ValueError, match="reconcile|pairs"):
        invalid.validate()
