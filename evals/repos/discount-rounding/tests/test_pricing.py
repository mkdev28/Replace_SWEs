import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pricing import apply_discount


def test_apply_discount_twenty_percent() -> None:
    assert apply_discount(100.0, 20.0) == 80.0
