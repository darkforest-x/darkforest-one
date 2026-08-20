from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from darkforest_one.candidate.service import validate_candidate_artifacts
from darkforest_one.candidate.store import CandidateArtifactManifest, CandidateArtifactStore
from darkforest_one.data.canonical import CanonicalBarStore, CanonicalSnapshot
from darkforest_one.data.service import validate_canonical_bars
from darkforest_one.governance.config import AppConfig
from darkforest_one.judgment import eligibility, lineage, report
from darkforest_one.judgment.artifact_manifest import JudgmentArtifactManifest
from darkforest_one.judgment.labels import FixedProtocolLabeler
from darkforest_one.judgment.store import JudgmentArtifactStore
from darkforest_one.judgment.walk_forward import (
    WalkForwardConfig,
    WalkForwardResult,
    run_walk_forward,
)

_complete_pairs = eligibility.complete_pairs
_metrics_document = report.metrics_document
_manifest_values = lineage.manifest_values
_lineage_values = lineage.lineage_values
_validate_lineage = lineage.validate_lineage
_is_unchanged = lineage.is_unchanged


@dataclass(frozen=True, slots=True)
class JudgmentBuildResult:
    changed: bool
    manifest: JudgmentArtifactManifest


@dataclass(frozen=True, slots=True)
class _ComputedJudgment:
    labels: pd.DataFrame
    walk_forward: WalkForwardResult
    metrics: dict[str, Any]
    censored_pair_count: int


def build_judgment_artifacts(
    *,
    config: AppConfig,
    canonical_store: CanonicalBarStore,
    candidate_store: CandidateArtifactStore,
    artifact_store: JudgmentArtifactStore,
    source_commit: str,
    created_at: datetime | None = None,
) -> JudgmentBuildResult:
    canonical, candidate_frame, candidate_manifest = _validated_inputs(
        config=config,
        canonical_store=canonical_store,
        candidate_store=candidate_store,
    )
    computed = _compute_judgment(
        config=config,
        canonical=canonical,
        candidate_frame=candidate_frame,
    )
    if created_at is None:
        created_at = datetime.now(UTC)
    manifest_values = _manifest_values(
        config=config,
        canonical=canonical,
        candidate_manifest=candidate_manifest,
        candidate_store=candidate_store,
        computed=computed,
        source_commit=source_commit,
        created_at=created_at,
    )

    existing = artifact_store.read()
    if existing is not None and _is_unchanged(
        existing_manifest=existing.manifest,
        config=config,
        canonical=canonical,
        candidate_manifest=candidate_manifest,
        candidate_store=candidate_store,
        computed=computed,
        source_commit=source_commit,
    ):
        return JudgmentBuildResult(changed=False, manifest=existing.manifest)

    snapshot = artifact_store.write(
        labels=computed.labels,
        predictions=computed.walk_forward.predictions,
        metrics=computed.metrics,
        model=computed.walk_forward.final_model,
        manifest_values=manifest_values,
    )
    return JudgmentBuildResult(changed=True, manifest=snapshot.manifest)


def validate_judgment_artifacts(
    *,
    config: AppConfig,
    canonical_store: CanonicalBarStore,
    candidate_store: CandidateArtifactStore,
    artifact_store: JudgmentArtifactStore,
) -> JudgmentArtifactManifest:
    canonical, candidate_frame, candidate_manifest = _validated_inputs(
        config=config,
        canonical_store=canonical_store,
        candidate_store=candidate_store,
    )
    snapshot = artifact_store.read()
    if snapshot is None:
        raise FileNotFoundError("judgment artifacts do not exist")
    _validate_lineage(
        manifest=snapshot.manifest,
        config=config,
        canonical=canonical,
        candidate_manifest=candidate_manifest,
        candidate_store=candidate_store,
    )
    recomputed = _compute_judgment(
        config=config,
        canonical=canonical,
        candidate_frame=candidate_frame,
    )
    for field, expected in lineage.content_hashes(recomputed).items():
        if getattr(snapshot.manifest, field) != expected:
            raise ValueError(f"judgment artifact {field} is not deterministically reproducible")
    if snapshot.manifest.final_model_iteration != (
        recomputed.walk_forward.final_model.best_iteration
    ):
        raise ValueError("judgment final model iteration is not reproducible")
    if snapshot.manifest.censored_pair_count != recomputed.censored_pair_count:
        raise ValueError("judgment censored pair count is not reproducible")
    return snapshot.manifest


def _validated_inputs(
    *,
    config: AppConfig,
    canonical_store: CanonicalBarStore,
    candidate_store: CandidateArtifactStore,
) -> tuple[CanonicalSnapshot, pd.DataFrame, CandidateArtifactManifest]:
    canonical = canonical_store.read()
    if canonical is None:
        raise FileNotFoundError("canonical snapshot does not exist")
    as_of = datetime.fromisoformat(canonical.manifest.as_of)
    if as_of > config.judgment.development_cutoff:
        raise ValueError("P2 development build refuses to consume the frozen holdout")
    validated_canonical = validate_canonical_bars(
        config=config,
        store=canonical_store,
        as_of=as_of,
    )
    if validated_canonical != canonical.manifest:
        raise RuntimeError("canonical snapshot changed while it was being validated")

    validated_candidate = validate_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=candidate_store,
    )
    candidate = candidate_store.read()
    if candidate is None:
        raise FileNotFoundError("candidate artifacts do not exist")
    if candidate.manifest != validated_candidate:
        raise RuntimeError("candidate artifacts changed while they were being validated")
    if datetime.fromisoformat(candidate.manifest.as_of) > config.judgment.development_cutoff:
        raise ValueError("P2 candidate lineage includes the frozen holdout")
    return canonical, candidate.dataset.frame, candidate.manifest


def _compute_judgment(
    *,
    config: AppConfig,
    canonical: CanonicalSnapshot,
    candidate_frame: pd.DataFrame,
) -> _ComputedJudgment:
    complete, censored_pair_count = _complete_pairs(
        candidate_frame,
        latest_close_time=canonical.bars[-1].close_time,
        max_holding_bars=config.strategy.max_holding_bars,
    )
    labeler = FixedProtocolLabeler(
        label_version=config.judgment.label_version,
        stop_atr=config.strategy.stop_atr,
        target_atr=config.strategy.target_atr,
        max_holding_bars=config.strategy.max_holding_bars,
        fee_bps_round_trip=config.costs.fee_bps_round_trip,
        slippage_bps_round_trip=config.costs.slippage_bps_round_trip,
    )
    labels = labeler.build(complete, canonical.bars)
    walk_config = WalkForwardConfig(
        min_train_samples=config.judgment.min_train_samples,
        calibration_samples=config.judgment.calibration_samples,
        test_samples=config.judgment.test_samples,
        step_samples=config.judgment.step_samples,
        random_seed=config.judgment.random_seed,
        n_estimators=config.judgment.n_estimators,
        learning_rate=config.judgment.learning_rate,
        num_leaves=config.judgment.num_leaves,
        max_depth=config.judgment.max_depth,
        min_child_samples=config.judgment.min_child_samples,
        early_stopping_rounds=config.judgment.early_stopping_rounds,
        threshold=config.strategy.threshold,
    )
    result = run_walk_forward(
        labels,
        feature_columns=config.judgment.feature_columns,
        config=walk_config,
    )
    metrics = _metrics_document(
        config=config,
        result=result,
        as_of=canonical.manifest.as_of,
        censored_pair_count=censored_pair_count,
    )
    return _ComputedJudgment(
        labels=labels,
        walk_forward=result,
        metrics=metrics,
        censored_pair_count=censored_pair_count,
    )
