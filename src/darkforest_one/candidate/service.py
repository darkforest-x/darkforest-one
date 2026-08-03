from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256

from darkforest_one.candidate.dataset import (
    CandidateDatasetBuilder,
    candidate_content_sha256,
    candidate_rows_content_sha256,
    control_rows_content_sha256,
    validate_candidate_frame,
)
from darkforest_one.candidate.ma_density import MaDensityDetector
from darkforest_one.candidate.store import (
    CandidateArtifactManifest,
    CandidateArtifactStore,
    diagnostics_json,
)
from darkforest_one.data.canonical import (
    CanonicalBarManifest,
    CanonicalBarStore,
    CanonicalSnapshot,
)
from darkforest_one.data.service import validate_canonical_bars
from darkforest_one.governance.config import AppConfig


@dataclass(frozen=True, slots=True)
class CandidateBuildResult:
    changed: bool
    manifest: CandidateArtifactManifest


def _detector(config: AppConfig) -> MaDensityDetector:
    return MaDensityDetector(
        bandwidth_atr_max=config.candidate.bandwidth_atr_max,
        volatility_percentile_max=config.candidate.volatility_percentile_max,
        protocol_version=config.protocol_version,
        source_version=config.candidate.version,
        timeframe=config.market.timeframe,
    )


def _builder(config: AppConfig) -> CandidateDatasetBuilder:
    return CandidateDatasetBuilder(
        detector=_detector(config),
        volatility_lookback_bars=config.candidate.volatility_lookback_bars,
        volatility_min_periods=config.candidate.volatility_min_periods,
        volatility_buckets=config.candidate.volatility_buckets,
        matcher_version=config.candidate.matcher_version,
        control_seed=config.candidate.control_seed,
    )


def _validated_canonical_snapshot(
    *,
    config: AppConfig,
    store: CanonicalBarStore,
) -> CanonicalSnapshot:
    snapshot = store.read()
    if snapshot is None:
        raise FileNotFoundError("canonical snapshot does not exist")
    as_of = datetime.fromisoformat(snapshot.manifest.as_of)
    validated_manifest = validate_canonical_bars(config=config, store=store, as_of=as_of)
    if validated_manifest != snapshot.manifest:
        raise RuntimeError("canonical snapshot changed while it was being validated")
    return snapshot


def _validate_lineage(
    *,
    config: AppConfig,
    candidate_manifest: CandidateArtifactManifest,
    canonical_manifest: CanonicalBarManifest,
) -> None:
    expected = {
        "protocol_version": config.protocol_version,
        "candidate_version": config.candidate.version,
        "matcher_version": config.candidate.matcher_version,
        "control_seed": config.candidate.control_seed,
        "exchange": config.market.exchange,
        "symbol": config.market.symbol,
        "timeframe": config.market.timeframe,
        "side": config.market.side,
        "candidate_config_sha256": config.candidate_fingerprint(),
        "canonical_content_sha256": canonical_manifest.content_sha256,
        "canonical_parquet_sha256": canonical_manifest.parquet_sha256,
        "canonical_config_sha256": canonical_manifest.config_sha256,
        "canonical_source_commit": canonical_manifest.source_commit,
        "as_of": canonical_manifest.as_of,
    }
    for field, value in expected.items():
        if getattr(candidate_manifest, field) != value:
            raise ValueError(f"candidate artifact {field} does not match verified lineage")


def build_candidate_artifacts(
    *,
    config: AppConfig,
    canonical_store: CanonicalBarStore,
    artifact_store: CandidateArtifactStore,
    source_commit: str,
    created_at: datetime | None = None,
) -> CandidateBuildResult:
    canonical_snapshot = _validated_canonical_snapshot(config=config, store=canonical_store)
    canonical_manifest = canonical_snapshot.manifest
    if created_at is None:
        created_at = datetime.now(UTC)

    builder = _builder(config)
    dataset = builder.build(canonical_snapshot.bars)
    detector = _detector(config)
    validate_candidate_frame(
        dataset.frame,
        detector=detector,
        volatility_buckets=config.candidate.volatility_buckets,
        matcher_version=config.candidate.matcher_version,
        control_seed=config.candidate.control_seed,
    )
    dataset_hash = candidate_content_sha256(dataset.frame)
    candidate_hash = candidate_rows_content_sha256(dataset.frame)
    control_hash = control_rows_content_sha256(dataset.frame)
    diagnostics_hash = sha256(diagnostics_json(dataset.diagnostics).encode("utf-8")).hexdigest()

    existing = artifact_store.read()
    if existing is not None:
        manifest = existing.manifest
        try:
            _validate_lineage(
                config=config,
                candidate_manifest=manifest,
                canonical_manifest=canonical_manifest,
            )
        except ValueError:
            lineage_matches = False
        else:
            lineage_matches = True
        unchanged = (
            manifest.dataset_content_sha256 == dataset_hash
            and manifest.candidate_content_sha256 == candidate_hash
            and manifest.control_content_sha256 == control_hash
            and manifest.diagnostics_sha256 == diagnostics_hash
            and manifest.source_commit == source_commit
            and lineage_matches
        )
        if unchanged:
            return CandidateBuildResult(changed=False, manifest=manifest)

    snapshot = artifact_store.write(
        dataset,
        protocol_version=config.protocol_version,
        candidate_version=config.candidate.version,
        matcher_version=config.candidate.matcher_version,
        control_seed=config.candidate.control_seed,
        exchange=config.market.exchange,
        symbol=config.market.symbol,
        timeframe=config.market.timeframe,
        side=config.market.side,
        candidate_config_sha256=config.candidate_fingerprint(),
        canonical_manifest=canonical_manifest,
        source_commit=source_commit,
        created_at=created_at,
    )
    return CandidateBuildResult(changed=True, manifest=snapshot.manifest)


def validate_candidate_artifacts(
    *,
    config: AppConfig,
    canonical_store: CanonicalBarStore,
    artifact_store: CandidateArtifactStore,
) -> CandidateArtifactManifest:
    canonical_manifest = _validated_canonical_snapshot(
        config=config,
        store=canonical_store,
    ).manifest
    snapshot = artifact_store.read()
    if snapshot is None:
        raise FileNotFoundError("candidate artifacts do not exist")
    _validate_lineage(
        config=config,
        candidate_manifest=snapshot.manifest,
        canonical_manifest=canonical_manifest,
    )
    validate_candidate_frame(
        snapshot.dataset.frame,
        detector=_detector(config),
        volatility_buckets=config.candidate.volatility_buckets,
        matcher_version=config.candidate.matcher_version,
        control_seed=config.candidate.control_seed,
    )
    return snapshot.manifest
