import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pagination import paginate


def test_paginate_returns_full_page() -> None:
    items = ["a", "b", "c", "d", "e"]
    assert paginate(items, page=1, page_size=3) == ["a", "b", "c"]
