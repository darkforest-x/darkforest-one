from __future__ import annotations

from typing import Any

from darkforest_one.governance.config import AppConfig
from darkforest_one.judgment.gate import economic_gate_from_metrics
from darkforest_one.judgment.metrics_validation import METRICS_SCHEMA_VERSION
from darkforest_one.judgment.walk_forward import WalkForwardResult


def metrics_document(
    *,
    config: AppConfig,
    result: WalkForwardResult,
    as_of: str,
    censored_pair_count: int,
) -> dict[str, Any]:
    gate = economic_gate(result)
    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "protocol_version": config.protocol_version,
        "label_version": config.judgment.label_version,
        "model_version": config.judgment.model_version,
        "as_of": as_of,
        "development_cutoff": config.judgment.development_cutoff.isoformat(),
        "feature_columns": list(config.judgment.feature_columns),
        "threshold": config.strategy.threshold,
        "split": {
            "min_train_samples": config.judgment.min_train_samples,
            "calibration_samples": config.judgment.calibration_samples,
            "test_samples": config.judgment.test_samples,
            "step_samples": config.judgment.step_samples,
            "purge_crossing_labels": True,
        },
        "costs": {
            "fee_bps_round_trip": config.costs.fee_bps_round_trip,
            "slippage_bps_round_trip": config.costs.slippage_bps_round_trip,
        },
        "censored_pair_count": censored_pair_count,
        "folds": result.folds,
        "overall": result.overall_metrics,
        "gate": gate,
    }


def economic_gate(result: WalkForwardResult) -> dict[str, Any]:
    return economic_gate_from_metrics(result.folds, result.overall_metrics)
