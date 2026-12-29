import pytest
from src.orders import calculate_order_total


def test_order_totals_by_tier() -> None:
    assert calculate_order_total(25.0, 4, "standard") == 100.0
    assert calculate_order_total(25.0, 4, "silver") == 95.0
    assert calculate_order_total(25.0, 4, "gold") == 85.0


def test_order_rejects_negative_quantity() -> None:
    with pytest.raises(ValueError):
        calculate_order_total(10.0, -1, "standard")
