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


def test_history_start_must_align_to_fifteen_minutes(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["data"]["history_start"] = "2024-01-01T00:01:00Z"
    path = tmp_path / "unaligned.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="15-minute boundary"):
        load_config(path)


def test_data_fingerprint_is_scoped_to_data_contract() -> None:
    config = load_config("configs/base.yaml")
    changed_strategy = config.strategy.model_copy(update={"threshold": 0.25})
    strategy_variant = config.model_copy(update={"strategy": changed_strategy})
    changed_data = config.data.model_copy(update={"stale_after_bars": 3})
    data_variant = config.model_copy(update={"data": changed_data})

    assert strategy_variant.fingerprint() != config.fingerprint()
    assert strategy_variant.data_fingerprint() == config.data_fingerprint()
    assert data_variant.data_fingerprint() != config.data_fingerprint()


def test_candidate_fingerprint_is_scoped_to_candidate_contract() -> None:
    config = load_config("configs/base.yaml")
    changed_strategy = config.strategy.model_copy(update={"threshold": 0.25})
    strategy_variant = config.model_copy(update={"strategy": changed_strategy})
    changed_candidate = config.candidate.model_copy(update={"control_seed": "another-seed"})
    candidate_variant = config.model_copy(update={"candidate": changed_candidate})

    assert strategy_variant.candidate_fingerprint() == config.candidate_fingerprint()
    assert candidate_variant.candidate_fingerprint() != config.candidate_fingerprint()


def test_candidate_volatility_window_fails_closed(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["candidate"]["volatility_lookback_bars"] = 10
    raw["candidate"]["volatility_min_periods"] = 11
    path = tmp_path / "invalid-candidate-window.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match="cannot exceed"):
        load_config(path)


def test_candidate_artifacts_cannot_overwrite_canonical_data() -> None:
    config = load_config("configs/base.yaml")
    candidate = config.candidate.model_copy(
        update={"dataset_path": config.data.canonical_path}
    )
    conflicting = config.model_copy(update={"candidate": candidate})

    with pytest.raises(ValueError, match="cannot overwrite"):
        validate_config(conflicting)
