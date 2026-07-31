from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from darkforest_one.governance.config import load_config, validate_config


def test_base_config_is_safe_and_stable() -> None:
    config = load_config("configs/base.yaml")
    assert config.market.side == "short"
    assert config.safety.live_orders_enabled is False
    assert len(config.fingerprint()) == 64
    assert config.fingerprint() == load_config("configs/base.yaml").fingerprint()


def test_live_orders_fail_closed() -> None:
    config = load_config("configs/base.yaml")
    unsafe_safety = config.safety.model_copy(update={"live_orders_enabled": True})
    unsafe = config.model_copy(update={"safety": unsafe_safety})
    with pytest.raises(ValueError, match="live orders"):
        validate_config(unsafe)


def test_market_scope_is_frozen() -> None:
    config = load_config("configs/base.yaml")
    changed_market = config.market.model_copy(update={"timeframe": "5m"})
    changed = config.model_copy(update={"market": changed_market})
    with pytest.raises(ValueError, match="market scope"):
        validate_config(changed)


def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["market"]["future_data"] = True
    path = tmp_path / "unknown.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)
