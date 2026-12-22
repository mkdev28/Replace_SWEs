import json
from pathlib import Path

import pytest

from backend.harness.config import ConfigError
from backend.harness.usage import (
    CostMeter,
    calculate_call_cost,
    format_cost,
    load_prices,
)
from backend.schemas.model import Usage


def test_load_repo_prices_and_calculate_call_cost() -> None:
    prices = load_prices(Path("configs/prices.yaml"))
    assert prices.usd_to_inr == 95.0

    usage = Usage(input_tokens=1_000_000, output_tokens=500_000)
    breakdown = calculate_call_cost(usage, "llama-3.1-8b-instant", prices)
    # 1M * $0.05 + 0.5M * $0.08 = $0.09 -> ₹8.55
    assert breakdown.cost_usd == pytest.approx(0.09)
    assert breakdown.cost_inr == pytest.approx(8.55)

    formatted = format_cost(breakdown.cost_usd, breakdown.cost_inr)
    assert "$" in formatted
    assert "₹" in formatted


def test_cost_meter_accumulates_and_warns_at_80_percent() -> None:
    prices = load_prices(Path("configs/prices.yaml"))
    meter = CostMeter(prices, token_cap=1000)

    meter.record(Usage(input_tokens=400, output_tokens=100), "llama-3.1-8b-instant")
    assert meter.total_tokens == 500
    assert not meter.warning_reached

    meter.record(Usage(input_tokens=250, output_tokens=50), "llama-3.1-8b-instant")
    assert meter.total_tokens == 800
    assert meter.warning_reached
    assert "$" in meter.summary()
    assert "₹" in meter.summary()


def test_unknown_model_price_fails_clearly() -> None:
    prices = load_prices(Path("configs/prices.yaml"))
    with pytest.raises(ConfigError, match="No price entry found"):
        calculate_call_cost(Usage(input_tokens=10, output_tokens=10), "unknown-model", prices)


def test_negative_price_in_table_fails_clearly(tmp_path: Path) -> None:
    bad_prices = tmp_path / "prices.yaml"
    bad_prices.write_text(
        json.dumps(
            {
                "usd_to_inr": 95.0,
                "models": {"m1": {"input_per_1m_usd": -0.1, "output_per_1m_usd": 0.1}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Invalid price table"):
        load_prices(bad_prices)
