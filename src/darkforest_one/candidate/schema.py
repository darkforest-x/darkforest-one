from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from typing import Any

import pandas as pd

from darkforest_one.features.moving_averages import MA_COLUMNS

CANDIDATE_DATASET_SCHEMA_VERSION = "candidate-dataset-v1"
DENSITY_DIAGNOSTICS_SCHEMA_VERSION = "density-diagnostics-v1"

SAMPLE_COLUMNS = (
    "sample_id",
    "candidate_id",
    "control_id",
    "sample_kind",
    "protocol_version",
    "symbol",
    "timeframe",
    "side",
    "candidate_source",
    "candidate_source_version",
    "signal_time",
    "candidate_signal_time",
    "bar_open_time",
    "bar_close_time",
    "bar_available_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "sma20",
    "sma60",
    "sma120",
    "ema20",
    "ema60",
    "ema120",
    "atr14",
    "normalized_atr14",
    "ma_bandwidth",
    "ma_bandwidth_atr",
    "ma_center",
    "price_distance_to_ma_center",
    "volatility_percentile",
    "candidate_confidence",
    "match_year_month",
    "match_four_hour_block",
    "match_is_weekend",
    "match_volatility_bucket",
    "match_price_distance_sign",
    "control_pool_size",
    "control_time_delta_seconds",
    "selection_sha256",
)

STRING_COLUMNS = (
    "sample_id",
    "candidate_id",
    "control_id",
    "sample_kind",
    "protocol_version",
    "symbol",
    "timeframe",
    "side",
    "candidate_source",
    "candidate_source_version",
    "match_year_month",
    "selection_sha256",
)
TIME_COLUMNS = (
    "signal_time",
    "candidate_signal_time",
    "bar_open_time",
    "bar_close_time",
    "bar_available_time",
)
FLOAT_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "sma20",
    "sma60",
    "sma120",
    "ema20",
    "ema60",
    "ema120",
    "atr14",
    "normalized_atr14",
    "ma_bandwidth",
    "ma_bandwidth_atr",
    "ma_center",
    "price_distance_to_ma_center",
    "volatility_percentile",
    "candidate_confidence",
)
INTEGER_COLUMNS = (
    "match_four_hour_block",
    "match_is_weekend",
    "match_volatility_bucket",
    "match_price_distance_sign",
    "control_pool_size",
    "control_time_delta_seconds",
)
CANDIDATE_INTRINSIC_COLUMNS = tuple(
    column
    for column in SAMPLE_COLUMNS
    if column
    not in {
        "control_id",
        "control_pool_size",
        "control_time_delta_seconds",
        "selection_sha256",
    }
)
ELIGIBLE_FEATURE_COLUMNS = (
    *MA_COLUMNS,
    "atr14",
    "atr_fraction",
    "ma_bandwidth",
    "ma_bandwidth_atr",
    "ma_center",
    "price_distance_to_ma_center",
    "volatility_percentile",
)


@dataclass(frozen=True, slots=True)
class CandidateDataset:
    frame: pd.DataFrame
    diagnostics: dict[str, Any]


def as_datetime(value: Any) -> datetime:
    converted = pd.Timestamp(value).to_pydatetime()
    if not isinstance(converted, datetime):
        raise TypeError("expected a scalar datetime value")
    return converted


def volatility_bucket(percentile: float, bucket_count: int) -> int:
    return min(max(ceil(percentile * bucket_count) - 1, 0), bucket_count - 1)


def distance_sign(value: float) -> int:
    if value < 0.0:
        return -1
    if value > 0.0:
        return 1
    return 0


def candidate_frame_from_records(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=list(SAMPLE_COLUMNS))
    for column in STRING_COLUMNS:
        frame[column] = frame[column].astype("string")
    for column in TIME_COLUMNS:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in FLOAT_COLUMNS:
        frame[column] = frame[column].astype("float64")
    for column in INTEGER_COLUMNS:
        frame[column] = frame[column].astype("int64")
    frame = frame.sort_values(
        ["candidate_signal_time", "sample_kind"],
        kind="stable",
    ).reset_index(drop=True)
    return frame.loc[:, list(SAMPLE_COLUMNS)]
