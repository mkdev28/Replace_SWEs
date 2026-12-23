import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pricing import apply_discount


def test_apply_discount_rounding_and_validation() -> None:
    assert apply_discount(19.99, 15.0) == 16.99
    assert apply_discount(50.0, 100.0) == 0.0
    assert apply_discount(50.0, 0.0) == 50.0
    with pytest.raises(ValueError):
        apply_discount(10.0, 105.0)
    with pytest.raises(ValueError):
        apply_discount(-1.0, 10.0)
