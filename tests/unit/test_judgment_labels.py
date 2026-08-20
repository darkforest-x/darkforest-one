from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pytest

from darkforest_one.candidate.schema import (
    SAMPLE_COLUMNS,
    candidate_frame_from_records,
)
from darkforest_one.domain.bar import Bar
from darkforest_one.judgment.labels import (
    LABEL_COLUMNS,
    FixedProtocolLabeler,
    validate_label_frame,
)

START = datetime(2024, 1, 1, tzinfo=UTC)


def bars_with(
    count: int = 60,
    *,
    overrides: dict[int, dict[str, float]] | None = None,
) -> tuple[Bar, ...]:
    changes = overrides or {}
    bars: list[Bar] = []
    for index in range(count):
        prices = {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
        }
        prices.update(changes.get(index, {}))
        open_time = START + timedelta(minutes=15 * index)
        bars.append(
            Bar(
                symbol="ETH-USDT-SWAP",
                timeframe="15m",
                open_time=open_time,
                close_time=open_time + timedelta(minutes=15),
                available_time=open_time + timedelta(minutes=15),
                open=prices["open"],
                high=prices["high"],
                low=prices["low"],
                close=prices["close"],
                volume=10.0,
            )
        )
    return tuple(bars)


def candidate_frame(bars: tuple[Bar, ...]) -> pd.DataFrame:
    candidate_source = bars[0]
    control_source = bars[4]
    candidate_signal_time = candidate_source.available_time

    def record(*, sample_kind: str, source: Bar) -> dict[str, Any]:
        is_candidate = sample_kind == "candidate"
        signal_time = source.available_time
        return {
            "sample_id": "candidate-1" if is_candidate else "control-sample-1",
            "candidate_id": "candidate-1",
            "control_id": "control-1",
            "sample_kind": sample_kind,
            "protocol_version": "df1-eth-15m-short-v1",
            "symbol": source.symbol,
            "timeframe": source.timeframe,
            "side": "short",
            "candidate_source": "ma_density_rule",
            "candidate_source_version": "ma-density-v1",
            "signal_time": signal_time,
            "candidate_signal_time": candidate_signal_time,
            "bar_open_time": source.open_time,
            "bar_close_time": source.close_time,
            "bar_available_time": source.available_time,
            "open": source.open,
            "high": source.high,
            "low": source.low,
            "close": source.close,
            "volume": source.volume,
            "sma20": 100.0,
            "sma60": 100.2,
            "sma120": 99.8,
            "ema20": 100.1,
            "ema60": 100.0,
            "ema120": 99.9,
            "atr14": 10.0,
            "normalized_atr14": 0.1,
            "ma_bandwidth": 0.4 if is_candidate else 5.0,
            "ma_bandwidth_atr": 0.04 if is_candidate else 0.5,
            "ma_center": 100.0,
            "price_distance_to_ma_center": 0.1,
            "volatility_percentile": 0.2,
            "candidate_confidence": 0.8,
            "match_year_month": "2024-01",
            "match_four_hour_block": 0,
            "match_is_weekend": 0,
            "match_volatility_bucket": 1,
            "match_price_distance_sign": 1,
            "control_pool_size": 3,
            "control_time_delta_seconds": int(
                (control_source.available_time - candidate_signal_time).total_seconds()
            ),
            "selection_sha256": "0" * 64,
        }

    return candidate_frame_from_records(
        [
            record(sample_kind="candidate", source=candidate_source),
            record(sample_kind="control", source=control_source),
        ]
    )


def labeler(*, max_holding_bars: int = 3) -> FixedProtocolLabeler:
    return FixedProtocolLabeler(
        label_version="fixed-next-bar-open-v1",
        stop_atr=1.0,
        target_atr=2.0,
        max_holding_bars=max_holding_bars,
        fee_bps_round_trip=8.0,
        slippage_bps_round_trip=4.0,
    )


def test_labels_every_sample_and_resolves_same_bar_collision_to_stop() -> None:
    bars = bars_with(
        overrides={
            1: {"open": 100.0, "high": 111.0, "low": 79.0, "close": 95.0},
            5: {"open": 200.0, "high": 205.0, "low": 179.0, "close": 190.0},
        }
    )
    samples = candidate_frame(bars)

    labels = labeler().build(samples, bars)

    assert tuple(labels.columns) == LABEL_COLUMNS
    assert tuple(labels.columns[: len(SAMPLE_COLUMNS)]) == SAMPLE_COLUMNS
    assert labels["sample_id"].tolist() == samples["sample_id"].tolist()
    candidate = labels.loc[labels["sample_kind"] == "candidate"].iloc[0]
    control = labels.loc[labels["sample_kind"] == "control"].iloc[0]

    assert candidate["entry_time"] == pd.Timestamp(START + timedelta(minutes=15))
    assert candidate["entry_price"] == 100.0
    assert candidate["stop_price"] == 110.0
    assert candidate["target_price"] == 80.0
    assert candidate["exit_reason"] == "stop"
    assert candidate["exit_price"] == 110.0
    assert candidate["holding_bars"] == 1
    assert candidate["exit_time"] == pd.Timestamp(START + timedelta(minutes=30))
    assert candidate["label_available_time"] == pd.Timestamp(
        START + timedelta(minutes=30)
    )
    assert candidate["gross_return"] == pytest.approx(-0.10)
    assert candidate["fee_return"] == pytest.approx(0.0008)
    assert candidate["slippage_return"] == pytest.approx(0.0004)
    assert candidate["net_return"] == pytest.approx(-0.1012)

    assert control["entry_time"] == pd.Timestamp(START + timedelta(minutes=75))
    assert control["exit_reason"] == "target"
    assert control["exit_price"] == 180.0
    assert control["holding_bars"] == 1
    assert control["gross_return"] == pytest.approx(0.10)
    assert control["net_return"] == pytest.approx(0.0988)

    validate_label_frame(
        labels,
        candidate_frame=samples,
        expected_label_version="fixed-next-bar-open-v1",
        stop_atr=1.0,
        target_atr=2.0,
        max_holding_bars=3,
        fee_bps_round_trip=8.0,
        slippage_bps_round_trip=4.0,
    )


def test_timeout_uses_last_allowed_bar_close() -> None:
    bars = bars_with()
    labels = labeler(max_holding_bars=3).build(candidate_frame(bars), bars)

    candidate = labels.loc[labels["sample_kind"] == "candidate"].iloc[0]
    control = labels.loc[labels["sample_kind"] == "control"].iloc[0]
    assert candidate["exit_reason"] == "timeout"
    assert candidate["holding_bars"] == 3
    assert candidate["exit_time"] == pd.Timestamp(START + timedelta(minutes=60))
    assert candidate["exit_price"] == 100.0
    assert control["exit_reason"] == "timeout"
    assert control["holding_bars"] == 3
    assert control["exit_time"] == pd.Timestamp(START + timedelta(minutes=120))


def test_stop_gap_uses_the_worse_bar_open_fill() -> None:
    bars = bars_with(
        overrides={
            2: {"open": 115.0, "high": 116.0, "low": 114.0, "close": 115.0},
        }
    )

    labels = labeler(max_holding_bars=3).build(candidate_frame(bars), bars)

    candidate = labels.loc[labels["sample_kind"] == "candidate"].iloc[0]
    assert candidate["entry_price"] == 100.0
    assert candidate["stop_price"] == 110.0
    assert candidate["exit_reason"] == "stop"
    assert candidate["exit_price"] == 115.0
    assert candidate["holding_bars"] == 2
    assert candidate["gross_return"] == pytest.approx(-0.15)


def test_favorable_target_gap_exits_before_a_later_intrabar_stop() -> None:
    bars = bars_with(
        overrides={
            2: {"open": 75.0, "high": 111.0, "low": 70.0, "close": 105.0},
        }
    )

    labels = labeler(max_holding_bars=3).build(candidate_frame(bars), bars)

    candidate = labels.loc[labels["sample_kind"] == "candidate"].iloc[0]
    assert candidate["entry_price"] == 100.0
    assert candidate["target_price"] == 80.0
    assert candidate["exit_reason"] == "target"
    assert candidate["exit_price"] == 80.0
    assert candidate["holding_bars"] == 2
    assert candidate["gross_return"] == pytest.approx(0.20)


def test_empty_candidate_dataset_produces_typed_empty_label_frame() -> None:
    samples = candidate_frame_from_records([])

    labels = labeler().build(samples, bars_with())

    assert labels.empty
    assert tuple(labels.columns) == LABEL_COLUMNS
    assert isinstance(labels["entry_time"].dtype, pd.DatetimeTZDtype)
    assert str(labels["entry_time"].dtype.tz) == "UTC"
    assert str(labels["entry_price"].dtype) == "float64"
    assert str(labels["holding_bars"].dtype) == "int64"
    validate_label_frame(labels, candidate_frame=samples)


def test_early_exits_do_not_require_the_full_timeout_tail() -> None:
    bars = bars_with(
        count=6,
        overrides={
            1: {"open": 100.0, "high": 111.0, "low": 99.0, "close": 105.0},
            5: {"open": 100.0, "high": 101.0, "low": 79.0, "close": 90.0},
        },
    )

    labels = labeler(max_holding_bars=48).build(candidate_frame(bars), bars)

    assert labels["exit_reason"].tolist() == ["stop", "target"]


def test_incomplete_future_path_fails_closed() -> None:
    bars = bars_with(
        count=7,
        overrides={
            1: {"open": 100.0, "high": 111.0, "low": 99.0, "close": 105.0},
        },
    )

    with pytest.raises(ValueError, match="control-sample-1.*future bars"):
        labeler(max_holding_bars=3).build(candidate_frame(bars), bars)


def test_validate_rejects_non_utc_timestamp() -> None:
    bars = bars_with()
    samples = candidate_frame(bars)
    labels = labeler().build(samples, bars)
    labels["entry_time"] = labels["entry_time"].dt.tz_localize(None)

    with pytest.raises(ValueError, match="entry_time.*UTC"):
        validate_label_frame(labels, candidate_frame=samples)


def test_validate_rejects_broken_cost_identity() -> None:
    bars = bars_with()
    samples = candidate_frame(bars)
    labels = labeler().build(samples, bars)
    labels.loc[0, "net_return"] += 0.01

    with pytest.raises(ValueError, match="net_return.*gross_return"):
        validate_label_frame(labels, candidate_frame=samples)


def test_validate_rejects_non_causal_time_order() -> None:
    bars = bars_with()
    samples = candidate_frame(bars)
    labels = labeler().build(samples, bars)
    labels.loc[0, "entry_time"] = labels.loc[0, "signal_time"] - pd.Timedelta(minutes=15)

    with pytest.raises(ValueError, match="causal"):
        validate_label_frame(labels, candidate_frame=samples)


def test_validate_requires_one_label_per_input_sample() -> None:
    bars = bars_with()
    samples = candidate_frame(bars)
    labels = labeler().build(samples, bars).iloc[:1].copy()

    with pytest.raises(ValueError, match="1:1"):
        validate_label_frame(labels, candidate_frame=samples)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"label_version": ""}, "label_version"),
        ({"stop_atr": 0.0}, "stop_atr"),
        ({"target_atr": 1.0}, "target_atr"),
        ({"max_holding_bars": 0}, "max_holding_bars"),
        ({"fee_bps_round_trip": -1.0}, "fee_bps_round_trip"),
        ({"slippage_bps_round_trip": float("inf")}, "slippage_bps_round_trip"),
    ],
)
def test_labeler_rejects_invalid_protocol_parameters(
    changes: dict[str, Any],
    message: str,
) -> None:
    parameters: dict[str, Any] = {
        "label_version": "fixed-next-bar-open-v1",
        "stop_atr": 1.0,
        "target_atr": 2.0,
        "max_holding_bars": 3,
        "fee_bps_round_trip": 8.0,
        "slippage_bps_round_trip": 4.0,
    }
    parameters.update(changes)

    with pytest.raises(ValueError, match=message):
        FixedProtocolLabeler(**parameters)
