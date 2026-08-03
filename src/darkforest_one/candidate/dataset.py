from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

import numpy as np
import pandas as pd

from darkforest_one.candidate.content import (
    candidate_content_sha256,
    candidate_rows_content_sha256,
    control_rows_content_sha256,
)
from darkforest_one.candidate.diagnostics import density_diagnostics
from darkforest_one.candidate.ma_density import MaDensityDetector
from darkforest_one.candidate.matching import matched_sample_frame
from darkforest_one.candidate.schema import (
    CANDIDATE_DATASET_SCHEMA_VERSION,
    DENSITY_DIAGNOSTICS_SCHEMA_VERSION,
    ELIGIBLE_FEATURE_COLUMNS,
    CandidateDataset,
    as_datetime,
    distance_sign,
    volatility_bucket,
)
from darkforest_one.candidate.validation import validate_candidate_frame
from darkforest_one.data.canonical import bars_to_frame
from darkforest_one.data.validator import validate_bar_sequence
from darkforest_one.domain.bar import Bar
from darkforest_one.features.moving_averages import add_moving_average_features

__all__ = [
    "CANDIDATE_DATASET_SCHEMA_VERSION",
    "DENSITY_DIAGNOSTICS_SCHEMA_VERSION",
    "CandidateDataset",
    "CandidateDatasetBuilder",
    "candidate_content_sha256",
    "candidate_rows_content_sha256",
    "control_rows_content_sha256",
    "validate_candidate_frame",
]


@dataclass(frozen=True, slots=True)
class CandidateDatasetBuilder:
    detector: MaDensityDetector
    volatility_lookback_bars: int
    volatility_min_periods: int
    volatility_buckets: int
    matcher_version: str
    control_seed: str

    def __post_init__(self) -> None:
        if self.volatility_lookback_bars < 2:
            raise ValueError("volatility_lookback_bars must be at least 2")
        if not 2 <= self.volatility_min_periods <= self.volatility_lookback_bars:
            raise ValueError(
                "volatility_min_periods must be within [2, volatility_lookback_bars]"
            )
        if not 2 <= self.volatility_buckets <= 20:
            raise ValueError("volatility_buckets must be within [2, 20]")
        if not self.matcher_version or not self.control_seed:
            raise ValueError("matcher_version and control_seed cannot be empty")

    def build(self, bars: Iterable[Bar]) -> CandidateDataset:
        materialized = tuple(bars)
        summary = validate_bar_sequence(materialized)
        if summary.timeframe != self.detector.timeframe:
            raise ValueError("bar timeframe does not match candidate detector")
        _validate_availability_order(materialized)
        features = add_moving_average_features(
            bars_to_frame(materialized),
            volatility_lookback_bars=self.volatility_lookback_bars,
            volatility_min_periods=self.volatility_min_periods,
        )
        observations = _eligible_observations(
            features,
            detector=self.detector,
            volatility_buckets=self.volatility_buckets,
        )
        frame = matched_sample_frame(
            observations,
            detector=self.detector,
            matcher_version=self.matcher_version,
            control_seed=self.control_seed,
        )
        validate_candidate_frame(
            frame,
            detector=self.detector,
            volatility_buckets=self.volatility_buckets,
            matcher_version=self.matcher_version,
            control_seed=self.control_seed,
        )
        diagnostics = density_diagnostics(
            features,
            observations,
            frame,
            detector=self.detector,
            volatility_buckets=self.volatility_buckets,
        )
        return CandidateDataset(frame=frame, diagnostics=diagnostics)


def _validate_availability_order(bars: Sequence[Bar]) -> None:
    previous: datetime | None = None
    for bar in bars:
        if previous is not None and bar.available_time < previous:
            raise ValueError("bar available_time must be monotonically non-decreasing")
        previous = bar.available_time


def _eligible_observations(
    features: pd.DataFrame,
    *,
    detector: MaDensityDetector,
    volatility_buckets: int,
) -> list[dict[str, Any]]:
    numeric = features.loc[:, list(ELIGIBLE_FEATURE_COLUMNS)].to_numpy(dtype="float64")
    eligible_mask = np.isfinite(numeric).all(axis=1)
    observations: list[dict[str, Any]] = []
    records = cast(list[dict[str, Any]], features.to_dict(orient="records"))
    for bar_index, (eligible, row) in enumerate(zip(eligible_mask, records, strict=True)):
        if not bool(eligible):
            continue
        signal_time = as_datetime(row["available_time"])
        bandwidth = float(row["ma_bandwidth_atr"])
        volatility = float(row["volatility_percentile"])
        candidate = detector.detect(
            symbol=str(row["symbol"]),
            signal_time=signal_time,
            ma_bandwidth_atr=bandwidth,
            volatility_percentile=volatility,
        )
        observation = dict(row)
        observation.update(
            {
                "bar_index": bar_index,
                "signal_time": signal_time,
                "candidate": candidate,
                "match_volatility_bucket": volatility_bucket(
                    volatility,
                    volatility_buckets,
                ),
                "match_price_distance_sign": distance_sign(
                    float(row["price_distance_to_ma_center"])
                ),
            }
        )
        observations.append(observation)
    return observations
