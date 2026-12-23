import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cache import TTLCache


def test_ttl_cache_expires_at_boundary() -> None:
    cache = TTLCache(ttl_seconds=10.0)
    cache.set("k", "v", now=0.0)
    assert cache.get("k", now=9.9) == "v"
    assert cache.get("k", now=10.0) is None
