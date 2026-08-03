from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from typing import Any, Literal, cast

import pandas as pd

from darkforest_one.candidate.ma_density import MaDensityDetector
from darkforest_one.candidate.schema import as_datetime, candidate_frame_from_records
from darkforest_one.domain.candidate import Candidate

SampleKind = Literal["candidate", "control"]
MatchKey = tuple[str, int, int, int, int]


def match_key(observation: dict[str, Any]) -> MatchKey:
    signal_time = cast(datetime, observation["signal_time"])
    return (
        signal_time.strftime("%Y-%m"),
        signal_time.hour // 4,
        int(signal_time.weekday() >= 5),
        int(observation["match_volatility_bucket"]),
        int(observation["match_price_distance_sign"]),
    )


def control_id(
    observation: dict[str, Any],
    *,
    detector: MaDensityDetector,
    matcher_version: str,
) -> str:
    raw = "|".join(
        (
            detector.protocol_version,
            str(observation["symbol"]),
            detector.timeframe,
            cast(datetime, observation["signal_time"]).isoformat(),
            matcher_version,
            "control",
        )
    )
    return sha256(raw.encode("utf-8")).hexdigest()[:24]


def selection_sha256(
    *,
    control_seed: str,
    matcher_version: str,
    candidate_id: str,
    control_signal_time: datetime,
) -> str:
    raw = "|".join(
        (
            control_seed,
            matcher_version,
            candidate_id,
            control_signal_time.isoformat(),
        )
    )
    return sha256(raw.encode("utf-8")).hexdigest()


def sample_id(candidate_id: str, selected_control_id: str, matcher_version: str) -> str:
    raw = "|".join(
        (candidate_id, selected_control_id, matcher_version, "matched-control")
    )
    return sha256(raw.encode("utf-8")).hexdigest()[:24]


def _sample_record(
    observation: dict[str, Any],
    *,
    sample_kind: SampleKind,
    candidate: Candidate,
    selected_control_id: str,
    control_pool_size: int,
    control_time_delta_seconds: int,
    selection_hash: str,
    matcher_version: str,
) -> dict[str, Any]:
    signal_time = cast(datetime, observation["signal_time"])
    row_id = (
        candidate.candidate_id
        if sample_kind == "candidate"
        else sample_id(candidate.candidate_id, selected_control_id, matcher_version)
    )
    return {
        "sample_id": row_id,
        "candidate_id": candidate.candidate_id,
        "control_id": selected_control_id,
        "sample_kind": sample_kind,
        "protocol_version": candidate.protocol_version,
        "symbol": candidate.symbol,
        "timeframe": candidate.timeframe,
        "side": candidate.side,
        "candidate_source": candidate.source,
        "candidate_source_version": candidate.source_version,
        "signal_time": signal_time,
        "candidate_signal_time": candidate.signal_time,
        "bar_open_time": as_datetime(observation["open_time"]),
        "bar_close_time": as_datetime(observation["close_time"]),
        "bar_available_time": as_datetime(observation["available_time"]),
        "open": float(observation["open"]),
        "high": float(observation["high"]),
        "low": float(observation["low"]),
        "close": float(observation["close"]),
        "volume": float(observation["volume"]),
        "sma20": float(observation["sma20"]),
        "sma60": float(observation["sma60"]),
        "sma120": float(observation["sma120"]),
        "ema20": float(observation["ema20"]),
        "ema60": float(observation["ema60"]),
        "ema120": float(observation["ema120"]),
        "atr14": float(observation["atr14"]),
        "normalized_atr14": float(observation["atr_fraction"]),
        "ma_bandwidth": float(observation["ma_bandwidth"]),
        "ma_bandwidth_atr": float(observation["ma_bandwidth_atr"]),
        "ma_center": float(observation["ma_center"]),
        "price_distance_to_ma_center": float(
            observation["price_distance_to_ma_center"]
        ),
        "volatility_percentile": float(observation["volatility_percentile"]),
        "candidate_confidence": candidate.confidence,
        "match_year_month": candidate.signal_time.strftime("%Y-%m"),
        "match_four_hour_block": candidate.signal_time.hour // 4,
        "match_is_weekend": int(candidate.signal_time.weekday() >= 5),
        "match_volatility_bucket": int(observation["match_volatility_bucket"]),
        "match_price_distance_sign": int(observation["match_price_distance_sign"]),
        "control_pool_size": control_pool_size,
        "control_time_delta_seconds": control_time_delta_seconds,
        "selection_sha256": selection_hash,
    }


def matched_sample_frame(
    observations: Sequence[dict[str, Any]],
    *,
    detector: MaDensityDetector,
    matcher_version: str,
    control_seed: str,
) -> pd.DataFrame:
    candidates = [item for item in observations if item["candidate"] is not None]
    control_pools: defaultdict[MatchKey, list[dict[str, Any]]] = defaultdict(list)
    for observation in observations:
        if observation["candidate"] is not None:
            continue
        if float(observation["volatility_percentile"]) > detector.volatility_percentile_max:
            continue
        if float(observation["ma_bandwidth_atr"]) <= detector.bandwidth_atr_max:
            continue
        control_pools[match_key(observation)].append(observation)

    records: list[dict[str, Any]] = []
    for candidate_observation in candidates:
        candidate = cast(Candidate, candidate_observation["candidate"])
        pool = control_pools[match_key(candidate_observation)]
        if not pool:
            key = match_key(candidate_observation)
            raise ValueError(
                "no matched random control for candidate "
                f"{candidate.candidate_id} in stratum {key}"
            )
        scored = [
            (
                selection_sha256(
                    control_seed=control_seed,
                    matcher_version=matcher_version,
                    candidate_id=candidate.candidate_id,
                    control_signal_time=cast(datetime, control["signal_time"]),
                ),
                control,
            )
            for control in pool
        ]
        selection_hash, selected = min(
            scored,
            key=lambda item: (item[0], cast(datetime, item[1]["signal_time"])),
        )
        selected_control_id = control_id(
            selected,
            detector=detector,
            matcher_version=matcher_version,
        )
        delta_seconds = int(
            (
                cast(datetime, selected["signal_time"])
                - cast(datetime, candidate_observation["signal_time"])
            ).total_seconds()
        )
        shared: dict[str, Any] = {
            "candidate": candidate,
            "selected_control_id": selected_control_id,
            "control_pool_size": len(pool),
            "control_time_delta_seconds": delta_seconds,
            "selection_hash": selection_hash,
            "matcher_version": matcher_version,
        }
        records.append(
            _sample_record(candidate_observation, sample_kind="candidate", **shared)
        )
        records.append(_sample_record(selected, sample_kind="control", **shared))
    return candidate_frame_from_records(records)
