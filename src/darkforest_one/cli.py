from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from darkforest_one.candidate.ma_density import MaDensityDetector
from darkforest_one.governance.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dfone", description="Darkforest One CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="validate the frozen protocol config")
    validate.add_argument("--config", default="configs/base.yaml")

    demo = subparsers.add_parser("demo-candidate", help="run the numerical candidate contract")
    demo.add_argument("--config", default="configs/base.yaml")
    demo.add_argument("--bandwidth-atr", type=float, default=0.20)
    demo.add_argument("--volatility-percentile", type=float, default=0.20)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(Path(args.config))
    if args.command == "validate-config":
        print(
            f"valid protocol={config.protocol_version} "
            f"config_sha256={config.fingerprint()} live_orders=false"
        )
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
