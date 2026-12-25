import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.limiter import SlidingWindowLimiter


def test_limiter_enforces_max_requests_and_expires_old() -> None:
    limiter = SlidingWindowLimiter(max_requests=2, window_s=10.0)
    assert limiter.allow(1.0) is True
    assert limiter.allow(2.0) is True
    assert limiter.allow(3.0) is False
    assert limiter.allow(12.0) is True
