from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any, cast

import numpy as np
import pandas as pd

from darkforest_one.candidate.ma_density import MaDensityDetector
from darkforest_one.candidate.schema import DENSITY_DIAGNOSTICS_SCHEMA_VERSION
from darkforest_one.domain.candidate import Candidate


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
        }
    array = np.asarray(values, dtype="float64")
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "p25": float(np.quantile(array, 0.25, method="linear")),
        "median": float(np.quantile(array, 0.50, method="linear")),
        "p75": float(np.quantile(array, 0.75, method="linear")),
        "max": float(array.max()),
    }


def _standardized_mean_difference(
    left: Sequence[float],
    right: Sequence[float],
) -> float | None:
    if not left or not right:
        return None
    left_array = np.asarray(left, dtype="float64")
    right_array = np.asarray(right, dtype="float64")
    left_variance = float(left_array.var(ddof=1)) if left_array.size > 1 else 0.0
    right_variance = float(right_array.var(ddof=1)) if right_array.size > 1 else 0.0
    pooled = ((left_variance + right_variance) / 2.0) ** 0.5
    difference = float(left_array.mean() - right_array.mean())
    if pooled == 0.0:
        return 0.0 if difference == 0.0 else None
    return float(difference / pooled)


def _candidate_runs(candidate_positions: Sequence[int]) -> tuple[list[int], int]:
    run_lengths: list[int] = []
    current_run = 0
    previous_position: int | None = None
    for position in candidate_positions:
        if previous_position is not None and position == previous_position + 1:
            current_run += 1
        else:
            if current_run:
                run_lengths.append(current_run)
            current_run = 1
        previous_position = position
    if current_run:
        run_lengths.append(current_run)
    repeated = sum(
        current - previous <= 48
        for previous, current in zip(candidate_positions, candidate_positions[1:], strict=False)
    )
    return run_lengths, repeated


def _grouped_density(
    observations: Sequence[dict[str, Any]],
    *,
    groups: Sequence[tuple[Any, Any]],
    key: str,
    selector: Callable[[dict[str, Any]], Any],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for label, expected in groups:
        eligible = [item for item in observations if selector(item) == expected]
        hits = sum(item["candidate"] is not None for item in eligible)
        output.append(
            {
                key: label,
                "eligible_count": len(eligible),
                "candidate_count": hits,
                "candidate_density": _ratio(hits, len(eligible)),
            }
        )
    return output


def density_diagnostics(
    features: pd.DataFrame,
    observations: Sequence[dict[str, Any]],
    frame: pd.DataFrame,
    *,
    detector: MaDensityDetector,
    volatility_buckets: int,
) -> dict[str, Any]:
    candidates = [item for item in observations if item["candidate"] is not None]
    eligible_count = len(observations)
    candidate_count = len(candidates)
    bandwidth_pass = [
        float(item["ma_bandwidth_atr"]) <= detector.bandwidth_atr_max
        for item in observations
    ]
    volatility_pass = [
        float(item["volatility_percentile"]) <= detector.volatility_percentile_max
        for item in observations
    ]
    bandwidth_pass_count = sum(bandwidth_pass)
    volatility_pass_count = sum(volatility_pass)
    bandwidth_only_count = sum(
        bandwidth and not volatility
        for bandwidth, volatility in zip(bandwidth_pass, volatility_pass, strict=True)
    )
    volatility_only_count = sum(
        volatility and not bandwidth
        for bandwidth, volatility in zip(bandwidth_pass, volatility_pass, strict=True)
    )
    positions = [int(item["bar_index"]) for item in candidates]
    run_lengths, repeated_within_48 = _candidate_runs(positions)

    months = sorted(
        {
            cast(datetime, item["signal_time"]).strftime("%Y-%m")
            for item in observations
        }
    )
    monthly = _grouped_density(
        observations,
        groups=[(month, month) for month in months],
        key="year_month",
        selector=lambda item: cast(datetime, item["signal_time"]).strftime("%Y-%m"),
    )
    four_hour = _grouped_density(
        observations,
        groups=[(block, block) for block in range(6)],
        key="block",
        selector=lambda item: cast(datetime, item["signal_time"]).hour // 4,
    )

    candidate_rows = frame.loc[frame["sample_kind"] == "candidate"]
    control_rows = frame.loc[frame["sample_kind"] == "control"]
    pool_sizes = [int(value) for value in candidate_rows["control_pool_size"]]
    control_reuse = Counter(str(value) for value in control_rows["control_id"])
    time_deltas = [abs(int(value)) for value in candidate_rows["control_time_delta_seconds"]]
    return {
        "schema_version": DENSITY_DIAGNOSTICS_SCHEMA_VERSION,
        "bar_count": len(features),
        "warmup_or_invalid_bar_count": len(features) - eligible_count,
        "eligible_count": eligible_count,
        "bandwidth_pass_count": bandwidth_pass_count,
        "bandwidth_pass_rate": _ratio(bandwidth_pass_count, eligible_count),
        "volatility_pass_count": volatility_pass_count,
        "volatility_pass_rate": _ratio(volatility_pass_count, eligible_count),
        "bandwidth_only_count": bandwidth_only_count,
        "volatility_only_count": volatility_only_count,
        "candidate_count": candidate_count,
        "candidate_density": _ratio(candidate_count, eligible_count),
        "control_count": int(len(control_rows)),
        "matched_control_coverage": 1.0,
        "volatility_bucket_count": volatility_buckets,
        "by_month": monthly,
        "by_four_hour_block": four_hour,
        "candidate_run_length": _summary([float(value) for value in run_lengths]),
        "repeat_within_48_bars_count": repeated_within_48,
        "repeat_within_48_bars_rate": _ratio(repeated_within_48, candidate_count),
        "candidate_bandwidth_atr": _summary(
            [float(item["ma_bandwidth_atr"]) for item in candidates]
        ),
        "candidate_volatility_percentile": _summary(
            [float(item["volatility_percentile"]) for item in candidates]
        ),
        "candidate_confidence": _summary(
            [cast(Candidate, item["candidate"]).confidence for item in candidates]
        ),
        "control_pool_size": _summary([float(value) for value in pool_sizes]),
        "control_time_delta_seconds_absolute": _summary(
            [float(value) for value in time_deltas]
        ),
        "unique_control_count": len(control_reuse),
        "control_reuse_count": _summary(
            [float(value) for value in control_reuse.values()]
        ),
        "matched_smd": {
            "normalized_atr14": _standardized_mean_difference(
                [float(value) for value in candidate_rows["normalized_atr14"]],
                [float(value) for value in control_rows["normalized_atr14"]],
            ),
            "volatility_percentile": _standardized_mean_difference(
                [float(value) for value in candidate_rows["volatility_percentile"]],
                [float(value) for value in control_rows["volatility_percentile"]],
            ),
        },
    }
