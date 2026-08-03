from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

from darkforest_one.candidate.artifact_manifest import (
    CANDIDATE_ARTIFACT_SCHEMA_VERSION,
    CandidateArtifactManifest,
    CandidateArtifactSnapshot,
    build_candidate_manifest,
    diagnostics_json,
    reject_json_constant,
    validate_density_diagnostics,
)
from darkforest_one.candidate.content import (
    candidate_content_sha256,
    candidate_rows_content_sha256,
    control_rows_content_sha256,
)
from darkforest_one.candidate.schema import CandidateDataset
from darkforest_one.candidate.validation import validate_candidate_frame
from darkforest_one.data.canonical import CanonicalBarManifest
from darkforest_one.governance.manifest import digest_file

__all__ = [
    "CANDIDATE_ARTIFACT_SCHEMA_VERSION",
    "CandidateArtifactManifest",
    "CandidateArtifactSnapshot",
    "CandidateArtifactStore",
    "diagnostics_json",
    "validate_density_diagnostics",
]


@dataclass(frozen=True, slots=True)
class CandidateArtifactStore:
    parquet_path: Path
    diagnostics_path: Path
    manifest_path: Path

    @staticmethod
    def _validate_frame_scope(
        frame: pd.DataFrame,
        *,
        protocol_version: str,
        candidate_version: str,
        symbol: str,
        timeframe: str,
        side: str,
    ) -> None:
        if frame.empty:
            return
        expected = {
            "protocol_version": protocol_version,
            "candidate_source": "ma_density_rule",
            "candidate_source_version": candidate_version,
            "symbol": symbol,
            "timeframe": timeframe,
            "side": side,
        }
        for column, value in expected.items():
            if set(frame[column].astype(str)) != {value}:
                raise ValueError(f"candidate dataset {column} does not match manifest scope")

    def _assert_consistent_presence(self) -> bool:
        states = (
            self.parquet_path.is_file(),
            self.diagnostics_path.is_file(),
            self.manifest_path.is_file(),
        )
        if any(states) and not all(states):
            raise ValueError(
                "candidate parquet, diagnostics, and manifest must all exist or all be absent"
            )
        return all(states)

    def read(self) -> CandidateArtifactSnapshot | None:
        if not self._assert_consistent_presence():
            return None
        raw_manifest = json.loads(
            self.manifest_path.read_text(encoding="utf-8"),
            parse_constant=reject_json_constant,
        )
        if not isinstance(raw_manifest, dict):
            raise ValueError("candidate manifest root must be an object")
        manifest = CandidateArtifactManifest.from_dict(raw_manifest)
        if digest_file(self.parquet_path).sha256 != manifest.parquet_sha256:
            raise ValueError("candidate parquet SHA-256 does not match manifest")
        if digest_file(self.diagnostics_path).sha256 != manifest.diagnostics_sha256:
            raise ValueError("candidate diagnostics SHA-256 does not match manifest")
        diagnostics = json.loads(
            self.diagnostics_path.read_text(encoding="utf-8"),
            parse_constant=reject_json_constant,
        )
        if not isinstance(diagnostics, dict):
            raise ValueError("candidate diagnostics root must be an object")
        validate_density_diagnostics(diagnostics)
        frame = pd.read_parquet(self.parquet_path)
        validate_candidate_frame(frame)
        self._validate_frame_scope(
            frame,
            protocol_version=manifest.protocol_version,
            candidate_version=manifest.candidate_version,
            symbol=manifest.symbol,
            timeframe=manifest.timeframe,
            side=manifest.side,
        )
        self._validate_loaded(frame, diagnostics, manifest)
        return CandidateArtifactSnapshot(
            dataset=CandidateDataset(frame=frame, diagnostics=diagnostics),
            manifest=manifest,
        )

    @staticmethod
    def _validate_loaded(
        frame: pd.DataFrame,
        diagnostics: dict[str, object],
        manifest: CandidateArtifactManifest,
    ) -> None:
        candidate_count = int((frame["sample_kind"] == "candidate").sum())
        control_count = int((frame["sample_kind"] == "control").sum())
        observed = {
            "row_count": len(frame),
            "candidate_count": candidate_count,
            "control_count": control_count,
            "eligible_count": diagnostics["eligible_count"],
            "warmup_or_invalid_bar_count": diagnostics["warmup_or_invalid_bar_count"],
        }
        if any(getattr(manifest, key) != value for key, value in observed.items()):
            raise ValueError("candidate dataset counts do not match manifest")
        if diagnostics["candidate_count"] != candidate_count:
            raise ValueError("diagnostics candidate_count does not match dataset")
        if diagnostics["control_count"] != control_count:
            raise ValueError("diagnostics control_count does not match dataset")
        semantic_hashes = (
            (candidate_content_sha256(frame), manifest.dataset_content_sha256),
            (candidate_rows_content_sha256(frame), manifest.candidate_content_sha256),
            (control_rows_content_sha256(frame), manifest.control_content_sha256),
        )
        if any(actual != expected for actual, expected in semantic_hashes):
            raise ValueError("candidate dataset semantic SHA-256 does not match manifest")
        start = None if frame.empty else frame["signal_time"].min().isoformat()
        end = None if frame.empty else frame["signal_time"].max().isoformat()
        if start != manifest.start_signal_time or end != manifest.end_signal_time:
            raise ValueError("candidate signal-time range does not match manifest")

    def write(
        self,
        dataset: CandidateDataset,
        *,
        protocol_version: str,
        candidate_version: str,
        matcher_version: str,
        control_seed: str,
        exchange: str,
        symbol: str,
        timeframe: str,
        side: str,
        candidate_config_sha256: str,
        canonical_manifest: CanonicalBarManifest,
        source_commit: str,
        created_at: datetime,
    ) -> CandidateArtifactSnapshot:
        validate_candidate_frame(dataset.frame)
        validate_density_diagnostics(dataset.diagnostics)
        self._validate_frame_scope(
            dataset.frame,
            protocol_version=protocol_version,
            candidate_version=candidate_version,
            symbol=symbol,
            timeframe=timeframe,
            side=side,
        )
        candidate_count = int((dataset.frame["sample_kind"] == "candidate").sum())
        control_count = int((dataset.frame["sample_kind"] == "control").sum())
        if dataset.diagnostics["candidate_count"] != candidate_count:
            raise ValueError("diagnostics candidate_count does not match dataset")
        if dataset.diagnostics["control_count"] != control_count:
            raise ValueError("diagnostics control_count does not match dataset")
        canonical_manifest.validate()
        for path in (self.parquet_path, self.diagnostics_path, self.manifest_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        token = uuid4().hex
        parquet_tmp = self.parquet_path.with_name(f".{self.parquet_path.name}.{token}.tmp")
        diagnostics_tmp = self.diagnostics_path.with_name(
            f".{self.diagnostics_path.name}.{token}.tmp"
        )
        manifest_tmp = self.manifest_path.with_name(f".{self.manifest_path.name}.{token}.tmp")
        try:
            dataset.frame.to_parquet(
                parquet_tmp,
                engine="pyarrow",
                compression="zstd",
                index=False,
            )
            diagnostics_tmp.write_text(diagnostics_json(dataset.diagnostics), encoding="utf-8")
            manifest = build_candidate_manifest(
                dataset,
                protocol_version=protocol_version,
                candidate_version=candidate_version,
                matcher_version=matcher_version,
                control_seed=control_seed,
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                side=side,
                candidate_config_sha256=candidate_config_sha256,
                canonical_content_sha256=canonical_manifest.content_sha256,
                canonical_parquet_sha256=canonical_manifest.parquet_sha256,
                canonical_config_sha256=canonical_manifest.config_sha256,
                canonical_source_commit=canonical_manifest.source_commit,
                source_commit=source_commit,
                as_of=canonical_manifest.as_of,
                created_at=created_at.isoformat(),
                parquet_sha256=digest_file(parquet_tmp).sha256,
                diagnostics_sha256=digest_file(diagnostics_tmp).sha256,
            )
            manifest_tmp.write_text(
                json.dumps(asdict(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            os.replace(parquet_tmp, self.parquet_path)
            os.replace(diagnostics_tmp, self.diagnostics_path)
            os.replace(manifest_tmp, self.manifest_path)
        finally:
            parquet_tmp.unlink(missing_ok=True)
            diagnostics_tmp.unlink(missing_ok=True)
            manifest_tmp.unlink(missing_ok=True)
        snapshot = self.read()
        if snapshot is None:
            raise RuntimeError("candidate artifacts disappeared after atomic write")
        return snapshot
