from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from test_candidate_store import configured_stores, synthetic_bars

from darkforest_one.candidate.service import build_candidate_artifacts
from darkforest_one.cli import build_parser
from darkforest_one.judgment.service import (
    build_judgment_artifacts,
    validate_judgment_artifacts,
)
from darkforest_one.judgment.store import JudgmentArtifactStore


def configured_judgment_store(tmp_path: Path) -> JudgmentArtifactStore:
    return JudgmentArtifactStore(
        labels_path=tmp_path / "judgment" / "labels.parquet",
        predictions_path=tmp_path / "judgment" / "predictions.parquet",
        metrics_path=tmp_path / "judgment" / "metrics.json",
        model_path=tmp_path / "models" / "model.txt",
        manifest_path=tmp_path / "judgment" / "manifest.json",
    )


def test_service_build_validate_and_noop(tmp_path: Path) -> None:
    config, canonical_store, candidate_store = configured_stores(tmp_path)
    judgment_store = configured_judgment_store(tmp_path)
    strategy = config.strategy.model_copy(
        update={
            "stop_atr": 1.0,
            "target_atr": 2.0,
            "max_holding_bars": 3,
        }
    )
    judgment = config.judgment.model_copy(
        update={
            "labels_path": judgment_store.labels_path,
            "predictions_path": judgment_store.predictions_path,
            "metrics_path": judgment_store.metrics_path,
            "model_path": judgment_store.model_path,
            "manifest_path": judgment_store.manifest_path,
            "min_train_samples": 10,
            "calibration_samples": 10,
            "test_samples": 10,
            "step_samples": 100,
            "n_estimators": 20,
            "min_child_samples": 1,
            "early_stopping_rounds": 3,
        }
    )
    config = config.model_copy(update={"strategy": strategy, "judgment": judgment})
    as_of = synthetic_bars()[-1].close_time
    build_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=candidate_store,
        source_commit="cafebabe",
        created_at=as_of,
    )

    first = build_judgment_artifacts(
        config=config,
        canonical_store=canonical_store,
        candidate_store=candidate_store,
        artifact_store=judgment_store,
        source_commit="feedface",
        created_at=as_of + timedelta(hours=1),
    )
    second = build_judgment_artifacts(
        config=config,
        canonical_store=canonical_store,
        candidate_store=candidate_store,
        artifact_store=judgment_store,
        source_commit="feedface",
        created_at=as_of + timedelta(hours=2),
    )
    validated = validate_judgment_artifacts(
        config=config,
        canonical_store=canonical_store,
        candidate_store=candidate_store,
        artifact_store=judgment_store,
    )

    assert first.changed is True
    assert second.changed is False
    assert second.manifest == first.manifest
    assert validated == first.manifest
    assert first.manifest.candidate_label_count > 0
    assert first.manifest.prediction_count > 0
    assert isinstance(first.manifest.gate_passed, bool)


def test_cli_parser_exposes_judgment_build_and_validate() -> None:
    parser = build_parser()

    build = parser.parse_args(
        ["judgment", "build", "--source-commit", "feedface"]
    )
    validate = parser.parse_args(["judgment", "validate"])

    assert build.command == "judgment"
    assert build.judgment_command == "build"
    assert build.source_commit == "feedface"
    assert validate.judgment_command == "validate"
