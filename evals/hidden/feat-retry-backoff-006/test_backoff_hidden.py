import pytest
from src.backoff import compute_backoff


def test_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_backoff(-1)
    with pytest.raises(ValueError):
        compute_backoff(0, base=0.0)
    with pytest.raises(ValueError):
        compute_backoff(0, base=5.0, cap=2.0)


def test_custom_base_and_cap() -> None:
    assert compute_backoff(0, base=1.5, cap=5.0) == 1.5
    assert compute_backoff(1, base=1.5, cap=5.0) == 3.0
    assert compute_backoff(2, base=1.5, cap=5.0) == 5.0
