from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from darkforest_one.candidate.ma_density import MaDensityDetector, ma_density_candidate_id
from darkforest_one.candidate.matching import control_id, sample_id, selection_sha256
from darkforest_one.candidate.schema import (
    FLOAT_COLUMNS,
    SAMPLE_COLUMNS,
    STRING_COLUMNS,
    TIME_COLUMNS,
    as_datetime,
    distance_sign,
    volatility_bucket,
)


def _is_lowercase_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def validate_candidate_frame(
    frame: pd.DataFrame,
    *,
    detector: MaDensityDetector | None = None,
    volatility_buckets: int | None = None,
    matcher_version: str | None = None,
    control_seed: str | None = None,
) -> None:
    if tuple(frame.columns) != SAMPLE_COLUMNS:
        raise ValueError("candidate dataset columns do not match the frozen schema")
    if frame.empty:
        return
    for column in STRING_COLUMNS:
        if frame[column].isna().any() or (frame[column].astype(str).str.len() == 0).any():
            raise ValueError(f"candidate dataset {column} values cannot be empty")
    if not np.isfinite(frame.loc[:, list(FLOAT_COLUMNS)].to_numpy(dtype="float64")).all():
        raise ValueError("candidate dataset numeric values must be finite")
    for column in TIME_COLUMNS:
        dtype = frame[column].dtype
        if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
            raise ValueError(f"{column} must be timezone-aware UTC")
    if set(frame["sample_kind"].astype(str)) != {"candidate", "control"}:
        raise ValueError("candidate dataset must contain candidate and control rows")
    if frame["sample_id"].duplicated().any():
        raise ValueError("candidate dataset sample_id values must be unique")
    valid_hashes = frame["selection_sha256"].map(
        lambda value: _is_lowercase_sha256(str(value))
    )
    if not valid_hashes.all():
        raise ValueError("selection_sha256 must contain lowercase SHA-256 digests")
    expected = frame.sort_values(
        ["candidate_signal_time", "sample_kind"],
        kind="stable",
    ).reset_index(drop=True)
    if not frame.reset_index(drop=True).equals(expected):
        raise ValueError("candidate dataset rows are not in deterministic order")

    for candidate_id, pair in frame.groupby("candidate_id", sort=False):
        kinds = Counter(pair["sample_kind"].astype(str))
        if kinds != Counter({"candidate": 1, "control": 1}):
            raise ValueError("each candidate must have exactly one candidate and one control row")
        candidate_row = pair.loc[pair["sample_kind"] == "candidate"].iloc[0]
        control_row = pair.loc[pair["sample_kind"] == "control"].iloc[0]
        if str(candidate_row["sample_id"]) != str(candidate_id):
            raise ValueError("candidate sample_id must equal candidate_id")
        if candidate_row["signal_time"] != candidate_row["candidate_signal_time"]:
            raise ValueError("candidate signal_time must equal candidate_signal_time")
        if not (pair["signal_time"] == pair["bar_available_time"]).all():
            raise ValueError("sample signal_time must equal bar_available_time")
        shared_columns = (
            "protocol_version",
            "symbol",
            "timeframe",
            "side",
            "candidate_source",
            "candidate_source_version",
            "control_id",
            "candidate_signal_time",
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
        if any(pair[column].nunique(dropna=False) != 1 for column in shared_columns):
            raise ValueError("candidate/control pair metadata does not match")
        if candidate_row["signal_time"] == control_row["signal_time"]:
            raise ValueError("candidate and control cannot use the same signal_time")
        if int(candidate_row["control_pool_size"]) <= 0:
            raise ValueError("control_pool_size must be positive")
        if str(candidate_row["side"]) != "short":
            raise ValueError("candidate dataset must remain short-only")
        for _, row in pair.iterrows():
            if not row["bar_open_time"] < row["bar_close_time"] <= row["bar_available_time"]:
                raise ValueError("sample bar times must satisfy open < close <= available")

        candidate_signal = as_datetime(candidate_row["signal_time"])
        control_signal = as_datetime(control_row["signal_time"])
        expected_delta = int((control_signal - candidate_signal).total_seconds())
        if int(candidate_row["control_time_delta_seconds"]) != expected_delta:
            raise ValueError("control_time_delta_seconds does not match sample times")
        candidate_match = _match_fields(candidate_row, candidate_signal)
        control_match = _match_fields(control_row, control_signal)
        stored_match = (
            str(candidate_row["match_year_month"]),
            int(candidate_row["match_four_hour_block"]),
            int(candidate_row["match_is_weekend"]),
            int(candidate_row["match_price_distance_sign"]),
        )
        if candidate_match != stored_match or control_match != stored_match:
            raise ValueError("candidate and control do not share the frozen match stratum")
        if detector is not None:
            _validate_detector_pair(
                candidate_id=str(candidate_id),
                candidate_row=candidate_row,
                control_row=control_row,
                candidate_signal=candidate_signal,
                control_signal=control_signal,
                detector=detector,
                volatility_buckets=volatility_buckets,
                matcher_version=matcher_version,
                control_seed=control_seed,
            )


def _match_fields(row: pd.Series, signal_time: object) -> tuple[str, int, int, int]:
    timestamp = as_datetime(signal_time)
    return (
        timestamp.strftime("%Y-%m"),
        timestamp.hour // 4,
        int(timestamp.weekday() >= 5),
        distance_sign(float(row["price_distance_to_ma_center"])),
    )


def _validate_detector_pair(
    *,
    candidate_id: str,
    candidate_row: pd.Series,
    control_row: pd.Series,
    candidate_signal: object,
    control_signal: object,
    detector: MaDensityDetector,
    volatility_buckets: int | None,
    matcher_version: str | None,
    control_seed: str | None,
) -> None:
    candidate_time = as_datetime(candidate_signal)
    control_time = as_datetime(control_signal)
    expected_lineage = {
        "protocol_version": detector.protocol_version,
        "timeframe": detector.timeframe,
        "candidate_source": "ma_density_rule",
        "candidate_source_version": detector.source_version,
    }
    if any(str(candidate_row[key]) != value for key, value in expected_lineage.items()):
        raise ValueError("candidate row lineage does not match frozen detector")
    expected_id = ma_density_candidate_id(
        protocol_version=detector.protocol_version,
        symbol=str(candidate_row["symbol"]),
        timeframe=detector.timeframe,
        signal_time=candidate_time,
        source_version=detector.source_version,
    )
    detected = detector.detect(
        symbol=str(candidate_row["symbol"]),
        signal_time=candidate_time,
        ma_bandwidth_atr=float(candidate_row["ma_bandwidth_atr"]),
        volatility_percentile=float(candidate_row["volatility_percentile"]),
    )
    if candidate_id != expected_id or detected is None:
        raise ValueError("candidate row does not satisfy frozen detector lineage")
    if abs(detected.confidence - float(candidate_row["candidate_confidence"])) > 1e-12:
        raise ValueError("candidate_confidence does not match the frozen detector")
    if float(control_row["volatility_percentile"]) > detector.volatility_percentile_max:
        raise ValueError("matched control must remain inside the low-volatility universe")
    if float(control_row["ma_bandwidth_atr"]) <= detector.bandwidth_atr_max:
        raise ValueError("matched control must fail only the MA-bandwidth condition")
    if volatility_buckets is not None:
        stored = int(candidate_row["match_volatility_bucket"])
        buckets = (
            volatility_bucket(float(candidate_row["volatility_percentile"]), volatility_buckets),
            volatility_bucket(float(control_row["volatility_percentile"]), volatility_buckets),
        )
        if buckets != (stored, stored):
            raise ValueError("control volatility bucket does not match candidate")
    if matcher_version is not None:
        expected_control = control_id(
            {"symbol": str(control_row["symbol"]), "signal_time": control_time},
            detector=detector,
            matcher_version=matcher_version,
        )
        if str(control_row["control_id"]) != expected_control:
            raise ValueError("control_id does not match frozen control lineage")
        expected_sample = sample_id(candidate_id, expected_control, matcher_version)
        if str(control_row["sample_id"]) != expected_sample:
            raise ValueError("control sample_id does not match frozen pair lineage")
        if control_seed is not None:
            expected_selection = selection_sha256(
                control_seed=control_seed,
                matcher_version=matcher_version,
                candidate_id=candidate_id,
                control_signal_time=control_time,
            )
            if str(control_row["selection_sha256"]) != expected_selection:
                raise ValueError("selection_sha256 does not match frozen matcher lineage")
