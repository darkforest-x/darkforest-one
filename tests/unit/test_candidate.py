from datetime import UTC, datetime

import numpy as np
import pytest

from darkforest_one.candidate.ma_density import MaDensityDetector

SIGNAL_TIME = datetime(2026, 7, 31, 6, 45, tzinfo=UTC)


def detector() -> MaDensityDetector:
    return MaDensityDetector(
        bandwidth_atr_max=0.35,
        volatility_percentile_max=0.40,
        protocol_version="df1-eth-15m-short-v1",
    )


def test_density_candidate_is_short_only() -> None:
    candidate = detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=0.20,
        volatility_percentile=0.20,
    )
    assert candidate is not None
    assert candidate.side == "short"
    assert candidate.source == "ma_density_rule"
    assert candidate.protocol_version == "df1-eth-15m-short-v1"


def test_density_candidate_rejects_wide_band() -> None:
    assert detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=0.60,
        volatility_percentile=0.20,
    ) is None


def test_density_candidate_rejects_high_volatility() -> None:
    assert detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=0.20,
        volatility_percentile=0.60,
    ) is None


def test_detector_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        MaDensityDetector(
            bandwidth_atr_max=0,
            volatility_percentile_max=0.40,
            protocol_version="df1-eth-15m-short-v1",
        )


def test_candidate_id_is_deterministic() -> None:
    first = detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=0.20,
        volatility_percentile=0.20,
    )
    second = detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=0.10,
        volatility_percentile=0.10,
    )
    assert first is not None and second is not None
    assert first.candidate_id == second.candidate_id


def test_density_threshold_boundaries_are_inclusive() -> None:
    at_boundary = detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=0.35,
        volatility_percentile=0.40,
    )
    above_bandwidth = detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=float(np.nextafter(0.35, np.inf)),
        volatility_percentile=0.40,
    )
    above_volatility = detector().detect(
        symbol="ETH-USDT-SWAP",
        signal_time=SIGNAL_TIME,
        ma_bandwidth_atr=0.35,
        volatility_percentile=float(np.nextafter(0.40, np.inf)),
    )

    assert at_boundary is not None
    assert above_bandwidth is None
    assert above_volatility is None
