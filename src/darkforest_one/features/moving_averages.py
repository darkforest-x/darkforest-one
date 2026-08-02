from __future__ import annotations

import numpy as np
import pandas as pd

MA_COLUMNS = ("sma20", "sma60", "sma120", "ema20", "ema60", "ema120")


def add_moving_average_features(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    result = frame.copy()
    for window in (20, 60, 120):
        result[f"sma{window}"] = result["close"].rolling(window).mean()
        result[f"ema{window}"] = result["close"].ewm(span=window, adjust=False).mean()

    previous_close = result["close"].shift(1)
    true_range = pd.concat(
        [
            result["high"] - result["low"],
            (result["high"] - previous_close).abs(),
            (result["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result["atr14"] = true_range.rolling(14).mean()

    ma_values = result.loc[:, list(MA_COLUMNS)]
    result["ma_bandwidth"] = ma_values.max(axis=1) - ma_values.min(axis=1)
    result["ma_bandwidth_atr"] = result["ma_bandwidth"] / result["atr14"].replace(0, np.nan)
    result["ma_center"] = ma_values.mean(axis=1)
    result["price_distance_to_ma_center"] = (
        result["close"] - result["ma_center"]
    ) / result["atr14"].replace(0, np.nan)
    return result
