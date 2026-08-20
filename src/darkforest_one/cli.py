from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from darkforest_one.candidate.ma_density import MaDensityDetector
from darkforest_one.candidate.service import (
    build_candidate_artifacts,
    validate_candidate_artifacts,
)
from darkforest_one.candidate.store import CandidateArtifactStore
from darkforest_one.data.canonical import CanonicalBarStore
from darkforest_one.data.okx_client import OkxHistoryClient, UrllibJsonTransport
from darkforest_one.data.service import update_canonical_bars, validate_canonical_bars
from darkforest_one.governance.config import AppConfig, load_config

if TYPE_CHECKING:
    from darkforest_one.judgment.store import JudgmentArtifactStore


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/base.yaml")


def _parse_as_of(raw: str | None) -> datetime:
    if raw is None:
        return datetime.now(UTC)
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("--as-of must be timezone-aware UTC")
    return parsed


def _resolve_source_commit(explicit: str | None) -> str:
    if explicit:
        return explicit
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    if status.returncode != 0 or status.stdout.strip():
        raise RuntimeError("tracked worktree must be clean; commit changes or pass --source-commit")
    process = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    commit = process.stdout.strip()
    if process.returncode != 0 or not commit:
        raise RuntimeError("cannot resolve source commit; pass --source-commit explicitly")
    return commit


def _canonical_store(config: AppConfig) -> CanonicalBarStore:
    return CanonicalBarStore(
        parquet_path=config.data.canonical_path,
        manifest_path=config.data.manifest_path,
    )


def _candidate_store(config: AppConfig) -> CandidateArtifactStore:
    return CandidateArtifactStore(
        parquet_path=config.candidate.dataset_path,
        diagnostics_path=config.candidate.diagnostics_path,
        manifest_path=config.candidate.manifest_path,
    )


def _judgment_store(config: AppConfig) -> JudgmentArtifactStore:
    from darkforest_one.judgment.store import JudgmentArtifactStore

    return JudgmentArtifactStore(
        labels_path=config.judgment.labels_path,
        predictions_path=config.judgment.predictions_path,
        metrics_path=config.judgment.metrics_path,
        model_path=config.judgment.model_path,
        manifest_path=config.judgment.manifest_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dfone", description="Darkforest One CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="validate the frozen protocol config")
    _add_config_argument(validate)

    demo = subparsers.add_parser("demo-candidate", help="run the numerical candidate contract")
    _add_config_argument(demo)
    demo.add_argument("--bandwidth-atr", type=float, default=0.20)
    demo.add_argument("--volatility-percentile", type=float, default=0.20)

    data = subparsers.add_parser("data", help="manage canonical closed-bar data")
    data_subparsers = data.add_subparsers(dest="data_command", required=True)

    data_update = data_subparsers.add_parser(
        "update",
        help="backfill or incrementally update the canonical OKX snapshot",
    )
    _add_config_argument(data_update)
    data_update.add_argument("--as-of", help="UTC ISO-8601 cutoff; defaults to current time")
    data_update.add_argument("--source-commit")

    data_validate = data_subparsers.add_parser(
        "validate",
        help="verify the canonical parquet, manifest, continuity, and freshness",
    )
    _add_config_argument(data_validate)
    data_validate.add_argument("--as-of", help="UTC ISO-8601 cutoff; defaults to current time")

    candidates = subparsers.add_parser(
        "candidates",
        help="build or validate the offline causal candidate artifacts",
    )
    candidate_subparsers = candidates.add_subparsers(
        dest="candidate_command",
        required=True,
    )
    candidate_build = candidate_subparsers.add_parser(
        "build",
        help="build candidates, diagnostics, and matched controls from canonical bars",
    )
    _add_config_argument(candidate_build)
    candidate_build.add_argument("--source-commit")
    candidate_validate = candidate_subparsers.add_parser(
        "validate",
        help="verify candidate artifacts and their canonical lineage",
    )
    _add_config_argument(candidate_validate)

    judgment = subparsers.add_parser(
        "judgment",
        help="build or validate fixed-protocol labels and walk-forward judgment artifacts",
    )
    judgment_subparsers = judgment.add_subparsers(
        dest="judgment_command",
        required=True,
    )
    judgment_build = judgment_subparsers.add_parser(
        "build",
        help="label candidates and run deterministic LightGBM walk-forward evaluation",
    )
    _add_config_argument(judgment_build)
    judgment_build.add_argument("--source-commit")
    judgment_validate = judgment_subparsers.add_parser(
        "validate",
        help="verify and deterministically regenerate judgment artifacts",
    )
    _add_config_argument(judgment_validate)
    return parser


def _run_data_command(args: argparse.Namespace, config: AppConfig) -> None:
    as_of = _parse_as_of(args.as_of)
    store = _canonical_store(config)
    if args.data_command == "validate":
        manifest = validate_canonical_bars(config=config, store=store, as_of=as_of)
        print(json.dumps(asdict(manifest), indent=2, sort_keys=True))
        return

    transport = UrllibJsonTransport(max_retries=config.data.max_retries)
    client = OkxHistoryClient(
        transport=transport,
        instrument=config.market.symbol,
        timeframe=config.market.timeframe,
        page_limit=config.data.request_limit,
        timeout_seconds=config.data.timeout_seconds,
        request_interval_seconds=config.data.request_interval_seconds,
    )
    result = update_canonical_bars(
        config=config,
        client=client,
        store=store,
        as_of=as_of,
        source_commit=_resolve_source_commit(args.source_commit),
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


def _run_candidate_command(args: argparse.Namespace, config: AppConfig) -> None:
    canonical_store = _canonical_store(config)
    artifact_store = _candidate_store(config)
    if args.candidate_command == "validate":
        manifest = validate_candidate_artifacts(
            config=config,
            canonical_store=canonical_store,
            artifact_store=artifact_store,
        )
        print(json.dumps(asdict(manifest), indent=2, sort_keys=True))
        return
    result = build_candidate_artifacts(
        config=config,
        canonical_store=canonical_store,
        artifact_store=artifact_store,
        source_commit=_resolve_source_commit(args.source_commit),
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


def _run_judgment_command(args: argparse.Namespace, config: AppConfig) -> None:
    from darkforest_one.judgment.service import (
        build_judgment_artifacts,
        validate_judgment_artifacts,
    )

    canonical_store = _canonical_store(config)
    candidate_store = _candidate_store(config)
    artifact_store = _judgment_store(config)
    if args.judgment_command == "validate":
        manifest = validate_judgment_artifacts(
            config=config,
            canonical_store=canonical_store,
            candidate_store=candidate_store,
            artifact_store=artifact_store,
        )
        print(json.dumps(asdict(manifest), indent=2, sort_keys=True))
        return
    result = build_judgment_artifacts(
        config=config,
        canonical_store=canonical_store,
        candidate_store=candidate_store,
        artifact_store=artifact_store,
        source_commit=_resolve_source_commit(args.source_commit),
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(Path(args.config))
    if args.command == "validate-config":
        print(
            f"valid protocol={config.protocol_version} "
            f"config_sha256={config.fingerprint()} live_orders=false"
        )
        return

    if args.command == "data":
        _run_data_command(args, config)
        return

    if args.command == "candidates":
        _run_candidate_command(args, config)
        return

    if args.command == "judgment":
        _run_judgment_command(args, config)
        return

    detector = MaDensityDetector(
        bandwidth_atr_max=config.candidate.bandwidth_atr_max,
        volatility_percentile_max=config.candidate.volatility_percentile_max,
        protocol_version=config.protocol_version,
        source_version=config.candidate.version,
        timeframe=config.market.timeframe,
    )
    candidate = detector.detect(
        symbol=config.market.symbol,
        signal_time=datetime.now(UTC),
        ma_bandwidth_atr=args.bandwidth_atr,
        volatility_percentile=args.volatility_percentile,
    )
    print(candidate)
