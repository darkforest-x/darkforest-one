from __future__ import annotations

from datetime import datetime
from importlib.metadata import version
from typing import Any, Protocol

import pandas as pd

from darkforest_one.candidate.store import CandidateArtifactManifest, CandidateArtifactStore
from darkforest_one.data.canonical import CanonicalSnapshot
from darkforest_one.governance.config import AppConfig
from darkforest_one.governance.manifest import digest_file
from darkforest_one.judgment.artifact_manifest import JudgmentArtifactManifest
from darkforest_one.judgment.content import (
    frame_content_sha256,
    json_content_sha256,
    text_content_sha256,
)
from darkforest_one.judgment.walk_forward import WalkForwardResult


class ComputedJudgment(Protocol):
    @property
    def labels(self) -> pd.DataFrame: ...

    @property
    def walk_forward(self) -> WalkForwardResult: ...

    @property
    def metrics(self) -> dict[str, Any]: ...

    @property
    def censored_pair_count(self) -> int: ...


def content_hashes(computed: ComputedJudgment) -> dict[str, str]:
    return {
        "labels_content_sha256": frame_content_sha256(computed.labels),
        "predictions_content_sha256": frame_content_sha256(
            computed.walk_forward.predictions
        ),
        "metrics_content_sha256": json_content_sha256(computed.metrics),
        "model_content_sha256": text_content_sha256(
            computed.walk_forward.final_model.model_text
        ),
    }


def manifest_values(
    *,
    config: AppConfig,
    canonical: CanonicalSnapshot,
    candidate_manifest: CandidateArtifactManifest,
    candidate_store: CandidateArtifactStore,
    computed: ComputedJudgment,
    source_commit: str,
    created_at: datetime,
) -> dict[str, Any]:
    return lineage_values(
        config=config,
        canonical=canonical,
        candidate_manifest=candidate_manifest,
        candidate_store=candidate_store,
        censored_pair_count=computed.censored_pair_count,
        source_commit=source_commit,
        created_at=created_at,
    )


def lineage_values(
    *,
    config: AppConfig,
    canonical: CanonicalSnapshot,
    candidate_manifest: CandidateArtifactManifest,
    candidate_store: CandidateArtifactStore,
    censored_pair_count: int,
    source_commit: str,
    created_at: datetime,
) -> dict[str, Any]:
    return {
        "protocol_version": config.protocol_version,
        "label_version": config.judgment.label_version,
        "model_version": config.judgment.model_version,
        "strategy_version": config.strategy.version,
        "exchange": config.market.exchange,
        "symbol": config.market.symbol,
        "timeframe": config.market.timeframe,
        "side": config.market.side,
        "threshold": config.strategy.threshold,
        "stop_atr": config.strategy.stop_atr,
        "target_atr": config.strategy.target_atr,
        "max_holding_bars": config.strategy.max_holding_bars,
        "fee_bps_round_trip": config.costs.fee_bps_round_trip,
        "slippage_bps_round_trip": config.costs.slippage_bps_round_trip,
        "development_cutoff": config.judgment.development_cutoff.isoformat(),
        "censored_pair_count": censored_pair_count,
        "candidate_content_sha256": candidate_manifest.dataset_content_sha256,
        "candidate_manifest_sha256": digest_file(candidate_store.manifest_path).sha256,
        "candidate_config_sha256": candidate_manifest.candidate_config_sha256,
        "canonical_content_sha256": canonical.manifest.content_sha256,
        "canonical_parquet_sha256": canonical.manifest.parquet_sha256,
        "canonical_config_sha256": canonical.manifest.config_sha256,
        "judgment_config_sha256": config.judgment_fingerprint(),
        "canonical_source_commit": canonical.manifest.source_commit,
        "candidate_source_commit": candidate_manifest.source_commit,
        "source_commit": source_commit,
        "lightgbm_version": version("lightgbm"),
        "sklearn_version": version("scikit-learn"),
        "as_of": canonical.manifest.as_of,
        "created_at": created_at.isoformat(),
    }


def validate_lineage(
    *,
    manifest: JudgmentArtifactManifest,
    config: AppConfig,
    canonical: CanonicalSnapshot,
    candidate_manifest: CandidateArtifactManifest,
    candidate_store: CandidateArtifactStore,
) -> None:
    expected = lineage_values(
        config=config,
        canonical=canonical,
        candidate_manifest=candidate_manifest,
        candidate_store=candidate_store,
        censored_pair_count=manifest.censored_pair_count,
        source_commit=manifest.source_commit,
        created_at=datetime.fromisoformat(manifest.created_at),
    )
    ignored = {"created_at", "source_commit", "censored_pair_count"}
    for field, value in expected.items():
        if field not in ignored and getattr(manifest, field) != value:
            raise ValueError(f"judgment artifact {field} does not match verified lineage")
    if tuple(manifest.feature_columns) != tuple(config.judgment.feature_columns):
        raise ValueError("judgment artifact feature_columns do not match config")


def is_unchanged(
    *,
    existing_manifest: JudgmentArtifactManifest,
    config: AppConfig,
    canonical: CanonicalSnapshot,
    candidate_manifest: CandidateArtifactManifest,
    candidate_store: CandidateArtifactStore,
    computed: ComputedJudgment,
    source_commit: str,
) -> bool:
    try:
        validate_lineage(
            manifest=existing_manifest,
            config=config,
            canonical=canonical,
            candidate_manifest=candidate_manifest,
            candidate_store=candidate_store,
        )
    except ValueError:
        return False
    expected: dict[str, str | int] = {
        **content_hashes(computed),
        "source_commit": source_commit,
        "censored_pair_count": computed.censored_pair_count,
        "final_model_iteration": computed.walk_forward.final_model.best_iteration,
    }
    return all(getattr(existing_manifest, field) == value for field, value in expected.items())
