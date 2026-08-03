from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Any, cast

import pandas as pd

from darkforest_one.candidate.schema import as_datetime
from darkforest_one.candidate.validation import validate_candidate_frame
from darkforest_one.data.validator import validate_bar_sequence
from darkforest_one.domain.bar import Bar
from darkforest_one.judgment.label_validation import (
    EXIT_REASONS,
    LABEL_COLUMNS,
    LABEL_FLOAT_COLUMNS,
    LABEL_SCHEMA_VERSION,
    LABEL_TIME_COLUMNS,
    LABEL_VALUE_COLUMNS,
    validate_label_frame,
)

__all__ = (
    "EXIT_REASONS",
    "LABEL_COLUMNS",
    "LABEL_FLOAT_COLUMNS",
    "LABEL_SCHEMA_VERSION",
    "LABEL_TIME_COLUMNS",
    "LABEL_VALUE_COLUMNS",
    "FixedProtocolLabeler",
    "validate_label_frame",
)


@dataclass(frozen=True, slots=True)
class FixedProtocolLabeler:
    label_version: str
    stop_atr: float
    target_atr: float
    max_holding_bars: int
    fee_bps_round_trip: float
    slippage_bps_round_trip: float

    def __post_init__(self) -> None:
        if not self.label_version:
            raise ValueError("label_version cannot be empty")
        if not isfinite(self.stop_atr) or self.stop_atr <= 0.0:
            raise ValueError("stop_atr must be finite and positive")
        if not isfinite(self.target_atr) or self.target_atr <= self.stop_atr:
            raise ValueError("target_atr must be finite and greater than stop_atr")
        if self.max_holding_bars <= 0:
            raise ValueError("max_holding_bars must be positive")
        if not isfinite(self.fee_bps_round_trip) or self.fee_bps_round_trip < 0.0:
            raise ValueError("fee_bps_round_trip must be finite and non-negative")
        if (
            not isfinite(self.slippage_bps_round_trip)
            or self.slippage_bps_round_trip < 0.0
        ):
            raise ValueError("slippage_bps_round_trip must be finite and non-negative")

    def build(
        self,
        candidate_frame: pd.DataFrame,
        bars: Iterable[Bar],
    ) -> pd.DataFrame:
        validate_candidate_frame(candidate_frame)
        materialized = tuple(bars)
        summary = validate_bar_sequence(materialized)
        _validate_available_time_order(materialized)
        if not candidate_frame.empty:
            symbols = set(candidate_frame["symbol"].astype(str))
            timeframes = set(candidate_frame["timeframe"].astype(str))
            if symbols != {summary.symbol} or timeframes != {summary.timeframe}:
                raise ValueError("candidate dataset market does not match canonical bars")

        bar_index_by_open_time = {
            bar.open_time: index for index, bar in enumerate(materialized)
        }
        label_records: list[dict[str, Any]] = []
        records = cast(list[dict[str, Any]], candidate_frame.to_dict(orient="records"))
        for row in records:
            sample_id = str(row["sample_id"])
            source_open_time = as_datetime(row["bar_open_time"])
            source_index = bar_index_by_open_time.get(source_open_time)
            if source_index is None:
                raise ValueError(
                    f"sample {sample_id} source bar is absent from canonical bars"
                )
            source_bar = materialized[source_index]
            _validate_source_row(sample_id=sample_id, row=row, source_bar=source_bar)

            entry_index = source_index + 1
            if entry_index >= len(materialized):
                raise ValueError(f"sample {sample_id} has no next bar for entry")
            entry_bar = materialized[entry_index]
            signal_time = as_datetime(row["signal_time"])
            if entry_bar.open_time < signal_time:
                raise ValueError(
                    f"sample {sample_id} next-bar entry would precede signal availability"
                )

            atr14 = float(row["atr14"])
            if not isfinite(atr14) or atr14 <= 0.0:
                raise ValueError(f"sample {sample_id} atr14 must be finite and positive")
            entry_price = entry_bar.open
            stop_price = entry_price + self.stop_atr * atr14
            target_price = entry_price - self.target_atr * atr14
            if not isfinite(stop_price) or not isfinite(target_price) or target_price <= 0.0:
                raise ValueError(f"sample {sample_id} produces invalid stop/target prices")

            outcome = _resolve_outcome(
                sample_id=sample_id,
                bars=materialized,
                entry_index=entry_index,
                stop_price=stop_price,
                target_price=target_price,
                max_holding_bars=self.max_holding_bars,
            )
            exit_bar, exit_price, holding_bars, exit_reason = outcome
            fee_return = self.fee_bps_round_trip / 10_000.0
            slippage_return = self.slippage_bps_round_trip / 10_000.0
            gross_return = (entry_price - exit_price) / entry_price
            net_return = gross_return - fee_return - slippage_return
            label_records.append(
                {
                    "label_version": self.label_version,
                    "entry_time": entry_bar.open_time,
                    "entry_price": entry_price,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "exit_time": exit_bar.close_time,
                    "label_available_time": exit_bar.available_time,
                    "exit_price": exit_price,
                    "holding_bars": holding_bars,
                    "exit_reason": exit_reason,
                    "fee_return": fee_return,
                    "slippage_return": slippage_return,
                    "gross_return": gross_return,
                    "net_return": net_return,
                }
            )

        result = _append_label_columns(candidate_frame, label_records)
        validate_label_frame(
            result,
            candidate_frame=candidate_frame,
            expected_label_version=self.label_version,
            stop_atr=self.stop_atr,
            target_atr=self.target_atr,
            max_holding_bars=self.max_holding_bars,
            fee_bps_round_trip=self.fee_bps_round_trip,
            slippage_bps_round_trip=self.slippage_bps_round_trip,
        )
        return result


def _validate_available_time_order(bars: tuple[Bar, ...]) -> None:
    previous: datetime | None = None
    for bar in bars:
        if previous is not None and bar.available_time < previous:
            raise ValueError("bar available_time must be monotonically non-decreasing")
        previous = bar.available_time


def _validate_source_row(
    *,
    sample_id: str,
    row: dict[str, Any],
    source_bar: Bar,
) -> None:
    if str(row["symbol"]) != source_bar.symbol or str(row["timeframe"]) != source_bar.timeframe:
        raise ValueError(f"sample {sample_id} source bar market does not match canonical bars")
    for column in ("close_time", "available_time"):
        row_column = "bar_close_time" if column == "close_time" else "bar_available_time"
        if as_datetime(row[row_column]) != getattr(source_bar, column):
            raise ValueError(
                f"sample {sample_id} source bar timestamps do not match canonical bars"
            )
    for column in ("open", "high", "low", "close", "volume"):
        if float(row[column]) != getattr(source_bar, column):
            raise ValueError(f"sample {sample_id} source OHLCV does not match canonical bars")


def _resolve_outcome(
    *,
    sample_id: str,
    bars: tuple[Bar, ...],
    entry_index: int,
    stop_price: float,
    target_price: float,
    max_holding_bars: int,
) -> tuple[Bar, float, int, str]:
    available_count = min(max_holding_bars, len(bars) - entry_index)
    for offset in range(available_count):
        bar = bars[entry_index + offset]
        holding_bars = offset + 1
        if bar.open >= stop_price:
            return bar, bar.open, holding_bars, "stop"
        if bar.open <= target_price:
            return bar, target_price, holding_bars, "target"
        if bar.high >= stop_price:
            return bar, stop_price, holding_bars, "stop"
        if bar.low <= target_price:
            return bar, target_price, holding_bars, "target"
    if available_count < max_holding_bars:
        raise ValueError(
            f"sample {sample_id} does not have enough future bars for a complete label"
        )
    timeout_bar = bars[entry_index + max_holding_bars - 1]
    return timeout_bar, timeout_bar.close, max_holding_bars, "timeout"


def _append_label_columns(
    candidate_frame: pd.DataFrame,
    label_records: list[dict[str, Any]],
) -> pd.DataFrame:
    result = candidate_frame.reset_index(drop=True).copy()
    result["label_version"] = pd.Series(
        [record["label_version"] for record in label_records],
        dtype="string",
    )
    for column in LABEL_TIME_COLUMNS:
        result[column] = pd.to_datetime(
            [record[column] for record in label_records],
            utc=True,
        )
    for column in LABEL_FLOAT_COLUMNS:
        result[column] = pd.Series(
            [record[column] for record in label_records],
            dtype="float64",
        )
    result["holding_bars"] = pd.Series(
        [record["holding_bars"] for record in label_records],
        dtype="int64",
    )
    result["exit_reason"] = pd.Series(
        [record["exit_reason"] for record in label_records],
        dtype="string",
    )
    return result.loc[:, list(LABEL_COLUMNS)]
