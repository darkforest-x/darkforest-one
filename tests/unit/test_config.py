import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from darkforest_one.governance.config import load_config, validate_config


def test_ml_dependencies_are_installed_for_checks_but_remain_optional() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    runtime_dependencies = project["dependencies"]
    ml_dependencies = project["optional-dependencies"]["ml"]

    assert not any(dependency.startswith("lightgbm") for dependency in runtime_dependencies)
    assert not any(dependency.startswith("scikit-learn") for dependency in runtime_dependencies)
    assert any(dependency.startswith("lightgbm") for dependency in ml_dependencies)
    assert any(dependency.startswith("scikit-learn") for dependency in ml_dependencies)
    install_command = '-m pip install -e ".[dev,ml]"'
    assert install_command in Path("Makefile").read_text(encoding="utf-8")
    assert install_command in Path(".github/workflows/ci.yml").read_text(encoding="utf-8")


def test_base_config_is_safe_and_stable() -> None:
    config = load_config("configs/base.yaml")
    assert config.market.side == "short"
    assert config.safety.live_orders_enabled is False
    assert config.judgment.label_version == "fixed-next-bar-open-v1"
    assert config.judgment.model_version == "lgbm-net-return-v1"
    assert config.judgment.development_cutoff == datetime(2026, 5, 4, tzinfo=UTC)
    assert config.judgment.feature_columns == (
        "ma_bandwidth_atr",
        "volatility_percentile",
        "normalized_atr14",
        "price_distance_to_ma_center",
        "candidate_confidence",
    )
    assert config.judgment.labels_path == Path(
        "data/research/judgment/lgbm-net-return-v1/labels.parquet"
    )
    assert config.judgment.predictions_path == Path(
        "data/research/judgment/lgbm-net-return-v1/predictions.parquet"
    )
    assert config.judgment.metrics_path == Path(
        "data/research/judgment/lgbm-net-return-v1/metrics.json"
    )
    assert config.judgment.manifest_path == Path(
        "data/research/judgment/lgbm-net-return-v1/manifest.json"
    )
    assert config.judgment.model_path == Path("models/registry/lgbm-net-return-v1.txt")
    assert config.judgment.min_train_samples == 20
    assert config.judgment.calibration_samples == 8
    assert config.judgment.test_samples == 8
    assert config.judgment.step_samples == 8
    assert config.judgment.random_seed == 1729
    assert config.judgment.n_estimators == 300
    assert config.judgment.learning_rate == 0.03
    assert config.judgment.num_leaves == 7
    assert config.judgment.max_depth == 3
    assert config.judgment.min_child_samples == 5
    assert config.judgment.early_stopping_rounds == 25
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


def test_judgment_fingerprint_covers_the_frozen_evaluation_contract() -> None:
    config = load_config("configs/base.yaml")
    protocol_variant = config.model_copy(
        update={
            "project": config.project.model_copy(
                update={"protocol_version": "df1-eth-15m-short-v2"}
            )
        }
    )
    market_variant = config.model_copy(
        update={"market": config.market.model_copy(update={"symbol": "BTC-USDT-SWAP"})}
    )
    judgment_variant = config.model_copy(
        update={
            "judgment": config.judgment.model_copy(update={"random_seed": 1730})
        }
    )
    strategy_variant = config.model_copy(
        update={"strategy": config.strategy.model_copy(update={"threshold": 0.25})}
    )
    costs_variant = config.model_copy(
        update={"costs": config.costs.model_copy(update={"fee_bps_round_trip": 9.0})}
    )

    fingerprint = config.judgment_fingerprint()
    assert len(fingerprint) == 64
    assert protocol_variant.judgment_fingerprint() != fingerprint
    assert market_variant.judgment_fingerprint() != fingerprint
    assert judgment_variant.judgment_fingerprint() != fingerprint
    assert strategy_variant.judgment_fingerprint() != fingerprint
    assert costs_variant.judgment_fingerprint() != fingerprint


def test_judgment_feature_contract_is_fixed(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"]["feature_columns"] = [
        "candidate_confidence",
        "ma_bandwidth_atr",
        "volatility_percentile",
        "normalized_atr14",
        "price_distance_to_ma_center",
    ]
    path = tmp_path / "changed-features.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_config(path)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("2026-05-04T00:00:00", "timezone-aware UTC"),
        ("2026-05-04T08:00:00+08:00", "timezone-aware UTC"),
    ],
)
def test_judgment_cutoff_must_be_utc(
    tmp_path: Path, value: str, message: str
) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"]["development_cutoff"] = value
    path = tmp_path / "invalid-cutoff.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match=message):
        load_config(path)


def test_judgment_cutoff_must_align_to_fifteen_minutes(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"]["development_cutoff"] = "2026-05-04T00:01:00Z"
    path = tmp_path / "unaligned-cutoff.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match="15-minute boundary"):
        load_config(path)


def test_judgment_cutoff_cannot_move_beyond_frozen_holdout(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"]["development_cutoff"] = "2026-05-04T00:15:00Z"
    path = tmp_path / "late-cutoff.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match="frozen holdout"):
        load_config(path)

    config = load_config("configs/base.yaml")
    unsafe = config.model_copy(
        update={
            "judgment": config.judgment.model_copy(
                update={"development_cutoff": datetime(2027, 5, 4, tzinfo=UTC)}
            )
        }
    )
    with pytest.raises(ValueError, match="frozen holdout"):
        validate_config(unsafe)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_train_samples", 0),
        ("calibration_samples", 0),
        ("test_samples", 0),
        ("step_samples", 0),
        ("random_seed", -1),
        ("n_estimators", 0),
        ("learning_rate", 0.0),
        ("learning_rate", 1.1),
        ("num_leaves", 1),
        ("max_depth", 0),
        ("min_child_samples", 0),
        ("early_stopping_rounds", 0),
    ],
)
def test_judgment_numeric_ranges_fail_closed(
    tmp_path: Path, field: str, value: int | float
) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"][field] = value
    path = tmp_path / f"invalid-{field}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_config(path)


def test_judgment_step_must_not_overlap_test_windows(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"]["step_samples"] = raw["judgment"]["test_samples"] - 1
    path = tmp_path / "overlapping-test-windows.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match="step_samples cannot be less than test_samples"):
        load_config(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("labels_path", "data/research/judgment/lgbm-net-return-v1/labels.json", "parquet"),
        (
            "predictions_path",
            "data/research/judgment/lgbm-net-return-v1/predictions.json",
            "parquet",
        ),
        ("metrics_path", "data/research/judgment/lgbm-net-return-v1/metrics.csv", "json"),
        ("manifest_path", "data/research/judgment/lgbm-net-return-v1/manifest.csv", "json"),
        ("model_path", "models/registry/lgbm-net-return-v1.bin", "txt"),
    ],
)
def test_judgment_artifact_suffixes_fail_closed(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"][field] = value
    path = tmp_path / f"invalid-{field}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match=message):
        load_config(path)


def test_judgment_artifacts_stay_in_versioned_directories(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"]["labels_path"] = "data/research/judgment/labels.parquet"
    path = tmp_path / "unversioned-labels.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match="versioned judgment directory"):
        load_config(path)


def test_judgment_artifact_paths_must_be_distinct(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    raw["judgment"]["predictions_path"] = raw["judgment"]["labels_path"]
    path = tmp_path / "conflicting-judgment-artifacts.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match="must be different"):
        load_config(path)


def test_judgment_artifacts_cannot_overwrite_upstream_artifacts() -> None:
    config = load_config("configs/base.yaml")
    judgment = config.judgment.model_copy(
        update={"labels_path": config.candidate.dataset_path}
    )
    conflicting = config.model_copy(update={"judgment": judgment})

    with pytest.raises(ValueError, match="cannot overwrite"):
        validate_config(conflicting)
