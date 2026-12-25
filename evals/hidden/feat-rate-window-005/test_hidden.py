import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.limiter import SlidingWindowLimiter


def test_limiter_exact_boundary_prunes_and_does_not_record_rejected() -> None:
    limiter = SlidingWindowLimiter(max_requests=1, window_s=5.0)
    assert limiter.allow(0.0) is True
    assert limiter.allow(2.0) is False
    # At t=5.0, t=0.0 is at (5.0 - 5.0) and must be pruned; rejected t=2.0 was not recorded.
    assert limiter.allow(5.0) is True
    assert limiter.allow(6.0) is False
