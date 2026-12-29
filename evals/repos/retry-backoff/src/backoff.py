def compute_backoff(attempt: int, base: float = 0.5, cap: float = 10.0) -> float:
    """Return bounded exponential backoff delay in seconds for attempt >= 0."""
    raise NotImplementedError("Implement compute_backoff")
