import pytest

from darkforest_one.domain.prediction import Prediction
from darkforest_one.strategy.policy import FixedPolicy


def policy() -> FixedPolicy:
    return FixedPolicy(
        protocol_version="df1-eth-15m-short-v1",
        strategy_version="fixed-policy-v1",
        threshold=0.01,
        risk_fraction=0.002,
        stop_atr=2.0,
        target_atr=4.0,
        max_holding_bars=48,
    )


def prediction(*, protocol_version: str = "df1-eth-15m-short-v1") -> Prediction:
    return Prediction(
        candidate_id="candidate-1",
        protocol_version=protocol_version,
        model_version="lgbm-v1",
        score=0.01,
        expected_net_return=0.001,
    )


def test_fixed_policy_accepts_score_at_threshold() -> None:
    decision = policy().decide(prediction())
    assert decision.accepted is True
    assert decision.reason == "score_pass"
    assert decision.protocol_version == "df1-eth-15m-short-v1"


def test_fixed_policy_rejects_protocol_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        policy().decide(prediction(protocol_version="df1-other"))
