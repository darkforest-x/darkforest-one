from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REQUIRED_PROTOCOL = "dx-15m-short-v1"


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    if config["project"]["protocol_version"] != REQUIRED_PROTOCOL:
        raise ValueError("unsupported protocol_version")
    market = config["market"]
    if market != {
        "exchange": "okx",
        "symbol": "ETH-USDT-SWAP",
        "timeframe": "15m",
        "side": "short",
    }:
        raise ValueError("v0.1 market scope is immutable")
    if config["safety"].get("live_orders_enabled") is not False:
        raise ValueError("live orders must remain disabled in v0.1")
