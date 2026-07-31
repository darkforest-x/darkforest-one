import numpy as np
import pandas as pd
import pandas.testing as pdt

from darkforest_one.features.moving_averages import add_moving_average_features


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


def test_moving_average_features_require_ohlc() -> None:
    frame = pd.DataFrame({"close": [1.0, 2.0]})
    try:
        add_moving_average_features(frame)
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("expected missing-column validation")
