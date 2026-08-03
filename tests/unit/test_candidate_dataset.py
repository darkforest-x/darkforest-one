from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from darkforest_one.candidate.dataset import (
    CandidateDataset,
    CandidateDatasetBuilder,
    candidate_content_sha256,
    candidate_rows_content_sha256,
    control_rows_content_sha256,
    validate_candidate_frame,
)
from darkforest_one.candidate.ma_density import MaDensityDetector
from darkforest_one.domain.bar import Bar


def synthetic_bars(count: int = 1600) -> tuple[Bar, ...]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    index = np.arange(count, dtype="float64")
    closes = 3000.0 + 8.0 * np.sin(index / 8.0) + 4.0 * np.sin(index / 37.0)
    return tuple(
        Bar(
            symbol="ETH-USDT-SWAP",
            timeframe="15m",
            open_time=start + timedelta(minutes=15 * offset),
            close_time=start + timedelta(minutes=15 * (offset + 1)),
            available_time=start + timedelta(minutes=15 * (offset + 1)),
            open=float(close),
            high=float(close + 3.0),
            low=float(close - 3.0),
            close=float(close),
            volume=10.0,
        )
        for offset, close in enumerate(closes)
    )


def builder(*, seed: str = "test-seed") -> CandidateDatasetBuilder:
    return CandidateDatasetBuilder(
        detector=MaDensityDetector(
            bandwidth_atr_max=0.60,
            volatility_percentile_max=0.50,
        ),
        volatility_lookback_bars=40,
        volatility_min_periods=40,
        volatility_buckets=2,
        matcher_version="volatility-bucket-random-v1",
        control_seed=seed,
    )


@pytest.fixture(scope="module")
def built_dataset() -> CandidateDataset:
    return builder().build(synthetic_bars())


def intrinsic_candidates(dataset: CandidateDataset) -> pd.DataFrame:
    excluded = {
        "control_id",
        "control_pool_size",
        "control_time_delta_seconds",
        "selection_sha256",
    }
    columns = [column for column in dataset.frame.columns if column not in excluded]
    return (
        dataset.frame.loc[dataset.frame["sample_kind"] == "candidate", columns]
        .reset_index(drop=True)
    )


def test_build_is_prefix_causal() -> None:
    prefix = synthetic_bars(1400)
    extended = synthetic_bars(1600)

    before = builder().build(prefix)
    after = builder().build(extended)
    cutoff = prefix[-1].available_time
    historical = intrinsic_candidates(after)
    historical = historical.loc[historical["signal_time"] <= cutoff].reset_index(drop=True)

    pdt.assert_frame_equal(intrinsic_candidates(before), historical)


def test_candidate_signal_time_is_source_available_time(built_dataset: CandidateDataset) -> None:
    first = built_dataset.frame.loc[built_dataset.frame["sample_kind"] == "candidate"].iloc[0]
    target_open_time = first["bar_open_time"].to_pydatetime()
    bars = synthetic_bars()
    delayed = tuple(
        replace(bar, available_time=bar.close_time + timedelta(minutes=1))
        if bar.open_time == target_open_time
        else bar
        for bar in bars
    )

    rebuilt = builder().build(delayed)
    row = rebuilt.frame.loc[
        (rebuilt.frame["sample_kind"] == "candidate")
        & (rebuilt.frame["bar_open_time"] == target_open_time)
    ].iloc[0]

    assert row["signal_time"].to_pydatetime() == row["bar_available_time"].to_pydatetime()
    assert row["signal_time"].to_pydatetime() == target_open_time + timedelta(minutes=16)


def test_controls_are_exact_low_volatility_wide_band_matches(
    built_dataset: CandidateDataset,
) -> None:
    frame = built_dataset.frame
    assert len(frame) == built_dataset.diagnostics["candidate_count"] * 2
    assert built_dataset.diagnostics["candidate_count"] > 0

    for _, pair in frame.groupby("candidate_id", sort=False):
        candidate = pair.loc[pair["sample_kind"] == "candidate"].iloc[0]
        control = pair.loc[pair["sample_kind"] == "control"].iloc[0]
        for column in (
            "match_year_month",
            "match_four_hour_block",
            "match_is_weekend",
            "match_volatility_bucket",
            "match_price_distance_sign",
        ):
            assert candidate[column] == control[column]
        assert candidate["ma_bandwidth_atr"] <= 0.60
        assert candidate["volatility_percentile"] <= 0.50
        assert control["ma_bandwidth_atr"] > 0.60
        assert control["volatility_percentile"] <= 0.50
        assert control["control_pool_size"] > 0


def test_rebuild_is_deterministic_and_seed_only_changes_controls(
    built_dataset: CandidateDataset,
) -> None:
    repeated = builder().build(synthetic_bars())
    another_seed = builder(seed="another-seed").build(synthetic_bars())

    pdt.assert_frame_equal(built_dataset.frame, repeated.frame)
    assert candidate_content_sha256(built_dataset.frame) == candidate_content_sha256(
        repeated.frame
    )
    pdt.assert_frame_equal(
        intrinsic_candidates(built_dataset),
        intrinsic_candidates(another_seed),
    )
    assert candidate_rows_content_sha256(
        built_dataset.frame
    ) == candidate_rows_content_sha256(another_seed.frame)
    assert control_rows_content_sha256(
        built_dataset.frame
    ) != control_rows_content_sha256(another_seed.frame)
    assert not built_dataset.frame.loc[
        built_dataset.frame["sample_kind"] == "control", "sample_id"
    ].equals(
        another_seed.frame.loc[
            another_seed.frame["sample_kind"] == "control", "sample_id"
        ]
    )


def test_zero_candidate_dataset_is_valid_and_json_safe() -> None:
    no_hits = CandidateDatasetBuilder(
        detector=MaDensityDetector(
            bandwidth_atr_max=0.01,
            volatility_percentile_max=0.0,
        ),
        volatility_lookback_bars=40,
        volatility_min_periods=40,
        volatility_buckets=2,
        matcher_version="volatility-bucket-random-v1",
        control_seed="test-seed",
    ).build(synthetic_bars(500))

    assert no_hits.frame.empty
    assert no_hits.diagnostics["candidate_count"] == 0
    assert no_hits.diagnostics["control_count"] == 0
    assert no_hits.diagnostics["candidate_density"] == 0.0
    assert candidate_content_sha256(no_hits.frame) == (
        "e3b0c44298fc1c149afbf4c8996fb924"
        "27ae41e4649b934ca495991b7852b855"
    )


def test_missing_control_pool_fails_before_returning_artifact() -> None:
    all_hits = CandidateDatasetBuilder(
        detector=MaDensityDetector(
            bandwidth_atr_max=100.0,
            volatility_percentile_max=1.0,
        ),
        volatility_lookback_bars=40,
        volatility_min_periods=40,
        volatility_buckets=2,
        matcher_version="volatility-bucket-random-v1",
        control_seed="test-seed",
    )

    with pytest.raises(ValueError, match="no matched random control"):
        all_hits.build(synthetic_bars(500))


def test_candidate_frame_rejects_non_finite_values(built_dataset: CandidateDataset) -> None:
    tampered = built_dataset.frame.copy()
    tampered.loc[0, "candidate_confidence"] = np.inf

    with pytest.raises(ValueError, match="finite"):
        validate_candidate_frame(tampered)


def test_candidate_frame_rejects_empty_lineage(built_dataset: CandidateDataset) -> None:
    tampered = built_dataset.frame.copy()
    tampered.loc[0, "protocol_version"] = ""

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_candidate_frame(tampered)
