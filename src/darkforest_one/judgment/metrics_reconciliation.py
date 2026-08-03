from __future__ import annotations

from typing import Any

import pandas as pd

from darkforest_one.judgment.evaluation import prediction_metrics
from darkforest_one.judgment.metrics_validation import ECONOMIC_KEYS


def validate_metrics_against_artifacts(
    *,
    metrics: dict[str, Any],
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
) -> None:
    controls = labels.loc[labels["sample_kind"].astype(str) == "control"].copy()
    controls.index = controls["candidate_id"].astype(str)
    fold_ids = sorted(predictions["fold_id"].astype(int).unique().tolist())
    if fold_ids != list(range(len(metrics["folds"]))):
        raise ValueError("judgment prediction fold IDs do not match metrics")
    control_frames: list[pd.DataFrame] = []
    for fold_id, stored in enumerate(metrics["folds"]):
        fold_predictions = predictions.loc[predictions["fold_id"] == fold_id].copy()
        fold_controls = _matched_controls(controls, fold_predictions)
        expected = prediction_metrics(fold_predictions, fold_controls)
        _compare_economics(stored, expected, name=f"fold {fold_id}")
        control_frames.append(fold_controls)
    all_controls = pd.concat(control_frames, ignore_index=True)
    expected_overall = prediction_metrics(predictions, all_controls)
    _compare_economics(metrics["overall"], expected_overall, name="overall")


def _matched_controls(
    controls: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    ids = predictions["candidate_id"].astype(str).tolist()
    try:
        matched = controls.loc[ids].copy()
    except KeyError as exc:
        raise ValueError("judgment predictions are missing matched controls") from exc
    return matched.reset_index(drop=True)


def _compare_economics(
    stored: dict[str, Any], expected: dict[str, Any], *, name: str
) -> None:
    for key in ("mae", *ECONOMIC_KEYS):
        if stored[key] != expected[key]:
            raise ValueError(f"judgment {name} economics do not match artifacts")
