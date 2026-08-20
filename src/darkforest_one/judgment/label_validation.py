from __future__ import annotations

from datetime import timedelta
from math import isclose, isfinite
from typing import Any, cast

import numpy as np
import pandas as pd

from darkforest_one.candidate.schema import SAMPLE_COLUMNS, as_datetime
from darkforest_one.candidate.validation import validate_candidate_frame

LABEL_SCHEMA_VERSION = "label-dataset-v1"
LABEL_VALUE_COLUMNS = (
    "label_version",
    "entry_time",
    "entry_price",
    "stop_price",
    "target_price",
    "exit_time",
    "label_available_time",
    "exit_price",
    "holding_bars",
    "exit_reason",
    "fee_return",
    "slippage_return",
    "gross_return",
    "net_return",
)
LABEL_COLUMNS = (*SAMPLE_COLUMNS, *LABEL_VALUE_COLUMNS)
LABEL_TIME_COLUMNS = ("entry_time", "exit_time", "label_available_time")
LABEL_FLOAT_COLUMNS = (
    "entry_price",
    "stop_price",
    "target_price",
    "exit_price",
    "fee_return",
    "slippage_return",
    "gross_return",
    "net_return",
)
EXIT_REASONS = frozenset({"stop", "target", "timeout"})

_BAR_INTERVAL = timedelta(minutes=15)
_FLOAT_TOLERANCE = 1e-12


def validate_label_frame(
    frame: pd.DataFrame,
    *,
    candidate_frame: pd.DataFrame | None = None,
    expected_label_version: str | None = None,
    stop_atr: float | None = None,
    target_atr: float | None = None,
    max_holding_bars: int | None = None,
    fee_bps_round_trip: float | None = None,
    slippage_bps_round_trip: float | None = None,
) -> None:
    if tuple(frame.columns) != LABEL_COLUMNS:
        raise ValueError("label dataset columns do not match the frozen schema")
    candidate_prefix = frame.loc[:, list(SAMPLE_COLUMNS)]
    if candidate_frame is not None:
        validate_candidate_frame(candidate_frame)
        if not candidate_prefix.reset_index(drop=True).equals(
            candidate_frame.reset_index(drop=True)
        ):
            raise ValueError("label dataset must preserve candidate samples 1:1")
    validate_candidate_frame(candidate_prefix)
    _validate_expected_arguments(
        stop_atr=stop_atr,
        target_atr=target_atr,
        max_holding_bars=max_holding_bars,
        fee_bps_round_trip=fee_bps_round_trip,
        slippage_bps_round_trip=slippage_bps_round_trip,
    )
    if expected_label_version is not None and not expected_label_version:
        raise ValueError("expected_label_version cannot be empty")
    if frame.empty:
        return

    _validate_column_values(frame, expected_label_version=expected_label_version)
    records = cast(list[dict[str, Any]], frame.to_dict(orient="records"))
    for row in records:
        _validate_label_row(
            row,
            stop_atr=stop_atr,
            target_atr=target_atr,
            max_holding_bars=max_holding_bars,
            fee_bps_round_trip=fee_bps_round_trip,
            slippage_bps_round_trip=slippage_bps_round_trip,
        )


def _validate_column_values(
    frame: pd.DataFrame,
    *,
    expected_label_version: str | None,
) -> None:
    for column in ("label_version", "exit_reason"):
        if frame[column].isna().any() or (frame[column].astype(str).str.len() == 0).any():
            raise ValueError(f"label dataset {column} values cannot be empty")
    if frame["label_version"].nunique(dropna=False) != 1:
        raise ValueError("label dataset must contain one label_version")
    if expected_label_version is not None and not (
        frame["label_version"].astype(str) == expected_label_version
    ).all():
        raise ValueError("label_version does not match the expected protocol")
    for column in LABEL_TIME_COLUMNS:
        dtype = frame[column].dtype
        if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
            raise ValueError(f"{column} must be timezone-aware UTC")
    for column in LABEL_FLOAT_COLUMNS:
        if not pd.api.types.is_float_dtype(frame[column].dtype):
            raise ValueError(f"{column} must use a floating-point dtype")
    if not np.isfinite(
        frame.loc[:, list(LABEL_FLOAT_COLUMNS)].to_numpy(dtype="float64")
    ).all():
        raise ValueError("label dataset numeric values must be finite")
    for column in ("entry_price", "stop_price", "target_price", "exit_price"):
        if (frame[column] <= 0.0).any():
            raise ValueError(f"{column} must be positive")
    if (frame[["fee_return", "slippage_return"]] < 0.0).any(axis=None):
        raise ValueError("label costs must be non-negative")
    if not pd.api.types.is_integer_dtype(frame["holding_bars"].dtype):
        raise ValueError("holding_bars must use an integer dtype")
    if (frame["holding_bars"] <= 0).any():
        raise ValueError("holding_bars must be positive")
    if not set(frame["exit_reason"].astype(str)).issubset(EXIT_REASONS):
        raise ValueError("exit_reason is not supported by the frozen protocol")
    for column in ("fee_return", "slippage_return"):
        if frame[column].nunique(dropna=False) != 1:
            raise ValueError(f"{column} must be fixed across the label dataset")


def _validate_expected_arguments(
    *,
    stop_atr: float | None,
    target_atr: float | None,
    max_holding_bars: int | None,
    fee_bps_round_trip: float | None,
    slippage_bps_round_trip: float | None,
) -> None:
    if stop_atr is not None and (not isfinite(stop_atr) or stop_atr <= 0.0):
        raise ValueError("expected stop_atr must be finite and positive")
    if target_atr is not None and (not isfinite(target_atr) or target_atr <= 0.0):
        raise ValueError("expected target_atr must be finite and positive")
    if stop_atr is not None and target_atr is not None and target_atr <= stop_atr:
        raise ValueError("expected target_atr must be greater than stop_atr")
    if max_holding_bars is not None and max_holding_bars <= 0:
        raise ValueError("expected max_holding_bars must be positive")
    for name, value in (
        ("fee_bps_round_trip", fee_bps_round_trip),
        ("slippage_bps_round_trip", slippage_bps_round_trip),
    ):
        if value is not None and (not isfinite(value) or value < 0.0):
            raise ValueError(f"expected {name} must be finite and non-negative")


def _validate_label_row(
    row: dict[str, Any],
    *,
    stop_atr: float | None,
    target_atr: float | None,
    max_holding_bars: int | None,
    fee_bps_round_trip: float | None,
    slippage_bps_round_trip: float | None,
) -> None:
    signal_time = as_datetime(row["signal_time"])
    entry_time = as_datetime(row["entry_time"])
    exit_time = as_datetime(row["exit_time"])
    label_available_time = as_datetime(row["label_available_time"])
    if not signal_time <= entry_time < exit_time <= label_available_time:
        raise ValueError("label timestamps do not satisfy causal ordering")
    if entry_time != as_datetime(row["bar_close_time"]):
        raise ValueError("entry_time must be the next bar open after the source bar")

    holding_bars = int(row["holding_bars"])
    if exit_time - entry_time != _BAR_INTERVAL * holding_bars:
        raise ValueError("holding_bars does not match entry/exit timestamps")
    if max_holding_bars is not None and holding_bars > max_holding_bars:
        raise ValueError("holding_bars exceeds the fixed protocol maximum")

    entry_price = float(row["entry_price"])
    stop_price = float(row["stop_price"])
    target_price = float(row["target_price"])
    exit_price = float(row["exit_price"])
    if not target_price < entry_price < stop_price:
        raise ValueError("short label prices must satisfy target < entry < stop")
    if stop_atr is not None and not _same_float(
        stop_price, entry_price + stop_atr * float(row["atr14"])
    ):
        raise ValueError("stop_price does not match the fixed ATR protocol")
    if target_atr is not None and not _same_float(
        target_price, entry_price - target_atr * float(row["atr14"])
    ):
        raise ValueError("target_price does not match the fixed ATR protocol")

    exit_reason = str(row["exit_reason"])
    if exit_reason == "timeout" and (
        max_holding_bars is not None and holding_bars != max_holding_bars
    ):
        raise ValueError("timeout labels must use the fixed maximum holding period")
    if exit_reason == "stop" and exit_price < stop_price and not _same_float(
        exit_price, stop_price
    ):
        raise ValueError("stop label exit_price cannot be better than stop_price")
    if exit_reason == "target" and not _same_float(exit_price, target_price):
        raise ValueError("target label exit_price must equal target_price")

    fee_return = float(row["fee_return"])
    slippage_return = float(row["slippage_return"])
    gross_return = float(row["gross_return"])
    expected_gross = (entry_price - exit_price) / entry_price
    if not _same_float(gross_return, expected_gross):
        raise ValueError("gross_return does not match short entry/exit prices")
    if not _same_float(
        float(row["net_return"]), gross_return - fee_return - slippage_return
    ):
        raise ValueError("net_return must equal gross_return minus costs")
    if fee_bps_round_trip is not None and not _same_float(
        fee_return, fee_bps_round_trip / 10_000.0
    ):
        raise ValueError("fee_return does not match round-trip bps")
    if slippage_bps_round_trip is not None and not _same_float(
        slippage_return, slippage_bps_round_trip / 10_000.0
    ):
        raise ValueError("slippage_return does not match round-trip bps")


def _same_float(left: float, right: float) -> bool:
    return isclose(left, right, rel_tol=_FLOAT_TOLERANCE, abs_tol=_FLOAT_TOLERANCE)
