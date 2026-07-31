from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from darkforest_x.candidate.ma_density import MaDensityDetector
from darkforest_x.governance.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dx", description="darkforest-x CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config")
    validate.add_argument("--config", default="configs/base.yaml")

    demo = subparsers.add_parser("demo-candidate")
    demo.add_argument("--config", default="configs/base.yaml")
    demo.add_argument("--bandwidth-atr", type=float, default=0.20)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(Path(args.config))
    if args.command == "validate-config":
        print(f"valid: {config['project']['protocol_version']}")
        return

    detector = MaDensityDetector(
        bandwidth_atr_max=float(config["candidate"]["bandwidth_atr_max"])
    )
    candidate = detector.detect(
        symbol=config["market"]["symbol"],
        signal_time=datetime.now(timezone.utc),
        ma_bandwidth_atr=args.bandwidth_atr,
    )
    print(candidate)
