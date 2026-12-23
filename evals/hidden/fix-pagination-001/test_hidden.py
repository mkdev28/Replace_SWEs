import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pagination import paginate


def test_paginate_last_page_and_bounds() -> None:
    items = ["a", "b", "c", "d", "e", "f"]
    assert paginate(items, page=2, page_size=3) == ["d", "e", "f"]
    assert paginate(items, page=3, page_size=3) == []
    with pytest.raises(ValueError):
        paginate(items, page=0, page_size=3)
