from src.backoff import compute_backoff


def test_exponential_progression() -> None:
    assert compute_backoff(0) == 0.5
    assert compute_backoff(1) == 1.0
    assert compute_backoff(3) == 4.0


def test_respects_cap() -> None:
    assert compute_backoff(10) == 10.0
