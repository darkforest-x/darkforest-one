from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import yaml

from darkforest_one.candidate.service import (
    build_candidate_artifacts,
    validate_candidate_artifacts,
)
from darkforest_one.candidate.store import CandidateArtifactStore
from darkforest_one.cli import main
from darkforest_one.data.canonical import CanonicalBarStore
from darkforest_one.domain.bar import Bar
from darkforest_one.governance.config import AppConfig, load_config
from darkforest_one.governance.manifest import digest_file

requires_pyarrow = pytest.mark.skipif(
    find_spec("pyarrow") is None,
    reason="pyarrow is unavailable in this runtime",
)


def synthetic_bars(count: int = 1600) -> tuple[Bar, ...]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    index = np.arange(count, dtype="float64")
    closes = 3000.0 + 8.0 * np.sin(index / 8.0) + 4.0 * np.sin(index / 37.0)
    return tuple(
        Bar(
            symbol="ETH-USDT-SWAP",
            timeframe="15m",
            open_time=start + timedelta(minutes=15 * offset),
            close_time=start + timedelta(minutes=15 * (offset + 1)),
            available_time=start + timedelta(minutes=15 * (offset + 1)),
            open=float(close),
            high=float(close + 3.0),
            low=float(close - 3.0),
            close=float(close),
            volume=10.0,
        )
        for offset, close in enumerate(closes)
    )


def configured_stores(
    tmp_path: Path,
) -> tuple[AppConfig, CanonicalBarStore, CandidateArtifactStore]:
    base = load_config("configs/base.yaml")
    canonical_store = CanonicalBarStore(
        tmp_path / "canonical" / "bars.parquet",
        tmp_path / "canonical" / "manifest.json",
    )
    artifact_store = CandidateArtifactStore(
        tmp_path / "candidates" / "samples.parquet",
        tmp_path / "candidates" / "diagnostics.json",
        tmp_path / "candidates" / "manifest.json",
    )
    data = base.data.model_copy(
        update={
            "canonical_path": canonical_store.parquet_path,
            "manifest_path": canonical_store.manifest_path,
            "stale_after_bars": 0,
        }
    )
    candidate = base.candidate.model_copy(
        update={
            "bandwidth_atr_max": 0.60,
            "volatility_percentile_max": 0.50,
            "volatility_lookback_bars": 40,
            "volatility_min_periods": 40,
            "volatility_buckets": 2,
            "control_seed": "test-seed",
            "dataset_path": artifact_store.parquet_path,
            "diagnostics_path": artifact_store.diagnostics_path,
            "manifest_path": artifact_store.manifest_path,
        }
    )
    config = base.model_copy(update={"data": data, "candidate": candidate})
    bars = synthetic_bars()
    as_of = bars[-1].close_time
    canonical_store.write(
        bars,
        protocol_version=config.protocol_version,
        exchange=config.market.exchange,
        config_sha256=config.data_fingerprint(),
        history_start=config.data.history_start,
        source_commit="deadbeef",
        as_of=as_of,
        created_at=as_of,
    )
    return config, canonical_store, artifact_store


@requires_pyarrow
def test_store_round_trip_and_service_noop(tmp_path: Path) -> None:
    config, canonical_store, artifact_store = configured_stores(tmp_path)
    as_of = synthetic_bars()[-1].close_time

    first = build_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
        source_commit="cafebabe",
        created_at=as_of,
    )
    second = build_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
        source_commit="cafebabe",
        created_at=as_of + timedelta(hours=1),
    )
    validated = validate_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
    )

    assert first.changed is True
    assert second.changed is False
    assert second.manifest == first.manifest
    assert validated == first.manifest
    assert first.manifest.candidate_count > 0
    assert first.manifest.candidate_count == first.manifest.control_count


@requires_pyarrow
def test_store_fails_closed_when_candidate_parquet_is_tampered(tmp_path: Path) -> None:
    config, canonical_store, artifact_store = configured_stores(tmp_path)
    as_of = synthetic_bars()[-1].close_time
    build_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
        source_commit="cafebabe",
        created_at=as_of,
    )

    with artifact_store.parquet_path.open("ab") as handle:
        handle.write(b"tamper")

    with pytest.raises(ValueError, match="parquet SHA-256"):
        artifact_store.read()


@requires_pyarrow
def test_store_detects_semantic_tamper_even_with_updated_file_hash(tmp_path: Path) -> None:
    config, canonical_store, artifact_store = configured_stores(tmp_path)
    as_of = synthetic_bars()[-1].close_time
    build_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
        source_commit="cafebabe",
        created_at=as_of,
    )
    frame = artifact_store.read()
    assert frame is not None
    tampered = frame.dataset.frame.copy()
    tampered.loc[0, "close"] = float(tampered.loc[0, "close"]) + 1.0
    tampered.to_parquet(artifact_store.parquet_path, engine="pyarrow", index=False)
    raw = json.loads(artifact_store.manifest_path.read_text(encoding="utf-8"))
    raw["parquet_sha256"] = digest_file(artifact_store.parquet_path).sha256
    artifact_store.manifest_path.write_text(
        json.dumps(raw, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="semantic SHA-256"):
        artifact_store.read()


def test_store_rejects_partial_artifact_set(tmp_path: Path) -> None:
    store = CandidateArtifactStore(
        tmp_path / "samples.parquet",
        tmp_path / "diagnostics.json",
        tmp_path / "manifest.json",
    )
    store.manifest_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="all exist or all be absent"):
        store.read()


@requires_pyarrow
def test_service_rejects_stale_canonical_lineage(tmp_path: Path) -> None:
    config, canonical_store, artifact_store = configured_stores(tmp_path)
    as_of = synthetic_bars()[-1].close_time
    build_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
        source_commit="cafebabe",
        created_at=as_of,
    )
    raw = json.loads(artifact_store.manifest_path.read_text(encoding="utf-8"))
    raw["canonical_content_sha256"] = "d" * 64
    artifact_store.manifest_path.write_text(
        json.dumps(raw, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="canonical_content_sha256"):
        validate_candidate_artifacts(
            config=config,
            canonical_store=canonical_store,
            artifact_store=artifact_store,
        )


@requires_pyarrow
def test_store_round_trips_a_legitimate_zero_candidate_artifact(tmp_path: Path) -> None:
    config, canonical_store, artifact_store = configured_stores(tmp_path)
    candidate = config.candidate.model_copy(
        update={
            "bandwidth_atr_max": 0.01,
            "volatility_percentile_max": 0.0,
        }
    )
    zero_config = config.model_copy(update={"candidate": candidate})
    as_of = synthetic_bars()[-1].close_time

    result = build_candidate_artifacts(
        config=zero_config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
        source_commit="cafebabe",
        created_at=as_of,
    )
    snapshot = artifact_store.read()

    assert result.manifest.row_count == 0
    assert result.manifest.start_signal_time is None
    assert snapshot is not None
    assert snapshot.dataset.frame.empty


@requires_pyarrow
def test_candidate_cli_builds_and_validates_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, _, _ = configured_stores(tmp_path)
    config_path = tmp_path / "candidate-cli.yaml"
    config_path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    monkeypatch.setattr("darkforest_one.cli.UrllibJsonTransport", None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dfone",
            "candidates",
            "build",
            "--config",
            str(config_path),
            "--source-commit",
            "cafebabe",
        ],
    )

    main()
    built = json.loads(capsys.readouterr().out)

    monkeypatch.setattr(
        sys,
        "argv",
        ["dfone", "candidates", "validate", "--config", str(config_path)],
    )
    main()
    validated = json.loads(capsys.readouterr().out)

    assert built["changed"] is True
    assert built["manifest"]["candidate_count"] > 0
    assert validated["candidate_count"] == built["manifest"]["candidate_count"]
