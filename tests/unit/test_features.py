import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from darkforest_one.features.moving_averages import (
    add_moving_average_features,
    causal_rolling_percentile,
)


def price_frame(rows: int = 160) -> pd.DataFrame:
    close = pd.Series(np.linspace(3000.0, 3400.0, rows), dtype="float64")
    return pd.DataFrame(
        {
            "high": close + 5.0,
            "low": close - 5.0,
            "close": close,
        }
    )


def test_moving_average_features_are_causal() -> None:
    original = price_frame()
    changed_future = original.copy()
    changed_future.loc[159, "close"] = 9000.0
    changed_future.loc[159, "high"] = 9010.0
    changed_future.loc[159, "low"] = 8990.0

    before = add_moving_average_features(original)
    after = add_moving_average_features(changed_future)

    pdt.assert_frame_equal(before.iloc[:159], after.iloc[:159])


def test_density_features_require_complete_120_bar_warmup() -> None:
    features = add_moving_average_features(price_frame(rows=120))

    assert features["ma_bandwidth"].iloc[:119].isna().all()
    assert features["ma_bandwidth_atr"].iloc[:119].isna().all()
    assert np.isfinite(features["ma_bandwidth"].iloc[119])
    assert np.isfinite(features["ma_bandwidth_atr"].iloc[119])


def test_causal_percentile_includes_current_value_and_uses_weak_ties() -> None:
    values = pd.Series([1.0, 2.0, 2.0, 1.0], dtype="float64")

    ranked = causal_rolling_percentile(values, lookback_bars=4, min_periods=2)

    assert np.isnan(ranked.iloc[0])
    assert ranked.iloc[1] == 1.0
    assert ranked.iloc[2] == 1.0
    assert ranked.iloc[3] == 0.5


def test_causal_percentile_is_prefix_stable() -> None:
    prefix = pd.Series(np.linspace(0.01, 0.04, 20), dtype="float64")
    extended = pd.concat([prefix, pd.Series([1000.0], dtype="float64")], ignore_index=True)

    before = causal_rolling_percentile(prefix, lookback_bars=8, min_periods=4)
    after = causal_rolling_percentile(extended, lookback_bars=8, min_periods=4)

    pdt.assert_series_equal(before, after.iloc[: len(before)], check_names=False)


@pytest.mark.parametrize(
    ("lookback_bars", "min_periods"),
    [(0, 1), (4, 0), (4, 5)],
)
def test_causal_percentile_rejects_invalid_windows(
    lookback_bars: int,
    min_periods: int,
) -> None:
    with pytest.raises(ValueError, match="lookback|min_periods"):
        causal_rolling_percentile(
            pd.Series([1.0], dtype="float64"),
            lookback_bars=lookback_bars,
            min_periods=min_periods,
        )


def test_moving_average_features_require_ohlc() -> None:
    frame = pd.DataFrame({"close": [1.0, 2.0]})
    try:
        add_moving_average_features(frame)
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("expected missing-column validation")
