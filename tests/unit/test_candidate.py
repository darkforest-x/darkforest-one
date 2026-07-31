from datetime import datetime, timezone

from darkforest_x.candidate.ma_density import MaDensityDetector


def test_density_candidate_is_short_only() -> None:
    detector = MaDensityDetector(bandwidth_atr_max=0.35)
    candidate = detector.detect(
        symbol="ETH-USDT-SWAP",
        signal_time=datetime(2026, 7, 31, 6, 45, tzinfo=timezone.utc),
        ma_bandwidth_atr=0.20,
    )
    assert candidate is not None
    assert candidate.side == "short"
    assert candidate.source == "ma_density_rule"


def test_density_candidate_rejects_wide_band() -> None:
    detector = MaDensityDetector(bandwidth_atr_max=0.35)
    assert detector.detect(
        symbol="ETH-USDT-SWAP",
        signal_time=datetime(2026, 7, 31, 6, 45, tzinfo=timezone.utc),
        ma_bandwidth_atr=0.60,
    ) is None
