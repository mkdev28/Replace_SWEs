from collections import deque


class SlidingWindowLimiter:
    """Simple in-memory sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_s: float) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self.max_requests = max_requests
        self.window_s = window_s
        self._timestamps: deque[float] = deque()

    def allow(self, timestamp: float) -> bool:
        """Return True and record timestamp if within rate limit, else False."""
        raise NotImplementedError("Implement allow")
