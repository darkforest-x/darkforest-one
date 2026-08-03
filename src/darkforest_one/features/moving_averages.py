from __future__ import annotations

from bisect import bisect_left, bisect_right, insort

import numpy as np
import pandas as pd

MA_COLUMNS = ("sma20", "sma60", "sma120", "ema20", "ema60", "ema120")


def causal_rolling_percentile(
    values: pd.Series,
    *,
    lookback_bars: int,
    min_periods: int,
) -> pd.Series:
    if lookback_bars < 1:
        raise ValueError("lookback_bars must be positive")
    if min_periods < 1:
        raise ValueError("min_periods must be positive")
    if min_periods > lookback_bars:
        raise ValueError("min_periods cannot exceed lookback_bars")
    numeric = values.astype("float64")
    raw = numeric.to_numpy(dtype="float64", copy=False)
    ranked = np.full(raw.shape, np.nan, dtype="float64")
    ordered_window: list[float] = []
    for index, current in enumerate(raw):
        expired_index = index - lookback_bars
        if expired_index >= 0:
            expired = float(raw[expired_index])
            if np.isfinite(expired):
                ordered_window.pop(bisect_left(ordered_window, expired))
        if np.isfinite(current):
            current_float = float(current)
            insort(ordered_window, current_float)
            if len(ordered_window) >= min_periods:
                ranked[index] = bisect_right(ordered_window, current_float) / len(
                    ordered_window
                )
    return pd.Series(ranked, index=values.index, name=values.name, dtype="float64")


def add_moving_average_features(
    frame: pd.DataFrame,
    *,
    volatility_lookback_bars: int = 2880,
    volatility_min_periods: int = 2880,
) -> pd.DataFrame:
    required = {"high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    result = frame.copy()
    for window in (20, 60, 120):
        result[f"sma{window}"] = result["close"].rolling(
            window,
            min_periods=window,
        ).mean()
        result[f"ema{window}"] = result["close"].ewm(
            span=window,
            adjust=False,
            min_periods=window,
        ).mean()

    previous_close = result["close"].shift(1)
    true_range = pd.concat(
        [
            result["high"] - result["low"],
            (result["high"] - previous_close).abs(),
            (result["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result["atr14"] = true_range.rolling(14, min_periods=14).mean()

    ma_values = result.loc[:, list(MA_COLUMNS)]
    result["ma_bandwidth"] = ma_values.max(axis=1, skipna=False) - ma_values.min(
        axis=1,
        skipna=False,
    )
    result["ma_bandwidth_atr"] = result["ma_bandwidth"] / result["atr14"].replace(0, np.nan)
    result["ma_center"] = ma_values.mean(axis=1, skipna=False)
    result["price_distance_to_ma_center"] = (
        result["close"] - result["ma_center"]
    ) / result["atr14"].replace(0, np.nan)
    result["atr_fraction"] = result["atr14"] / result["close"].replace(0, np.nan)
    result["volatility_percentile"] = causal_rolling_percentile(
        result["atr_fraction"],
        lookback_bars=volatility_lookback_bars,
        min_periods=volatility_min_periods,
    )
    return result
