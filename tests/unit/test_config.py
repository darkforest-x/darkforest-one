from darkforest_x.governance.config import load_config


def test_base_config_is_safe() -> None:
    config = load_config("configs/base.yaml")
    assert config["market"]["side"] == "short"
    assert config["safety"]["live_orders_enabled"] is False
