from typing import Any


class TTLCache:
    """Simple in-memory key-value cache with time-to-live expiry."""

    def __init__(self, ttl_seconds: float) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self._ttl = ttl_seconds
        self._entries: dict[str, tuple[Any, float]] = {}

    def set(self, key: str, value: Any, *, now: float) -> None:
        self._entries[key] = (value, now + self._ttl)

    def get(self, key: str, *, now: float) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if now > expires_at:
            del self._entries[key]
            return None
        return value
