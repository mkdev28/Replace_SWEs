import pytest
from src.orders import apply_tier_discount, calculate_order_total


def test_apply_tier_discount_rates() -> None:
    assert apply_tier_discount(100.0, "standard") == 100.0
    assert apply_tier_discount(100.0, "silver") == 95.0
    assert apply_tier_discount(100.0, "gold") == 85.0


def test_apply_tier_discount_validation() -> None:
    with pytest.raises(ValueError):
        apply_tier_discount(-1.0, "gold")
    with pytest.raises(ValueError):
        apply_tier_discount(10.0, "platinum")


def test_calculate_order_total_preserves_behavior() -> None:
    assert calculate_order_total(19.99, 2, "silver") == 37.98
