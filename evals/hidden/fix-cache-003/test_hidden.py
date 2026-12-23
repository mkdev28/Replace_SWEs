import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cache import TTLCache


def test_ttl_cache_evicts_expired_and_validates_ttl() -> None:
    cache = TTLCache(ttl_seconds=5.0)
    cache.set("a", 42, now=100.0)
    assert cache.get("a", now=104.999) == 42
    assert cache.get("a", now=105.0) is None
    assert cache.get("missing", now=105.0) is None
    with pytest.raises(ValueError):
        TTLCache(ttl_seconds=0.0)
