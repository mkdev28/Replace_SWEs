import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.slug import slugify


def test_slugify_collapses_and_strips_separators() -> None:
    assert slugify("  --Hello---World!!  ") == "hello-world"
    assert slugify("v2.0 Release 2026") == "v2-0-release-2026"


def test_slugify_empty_and_punctuation_only() -> None:
    assert slugify("") == ""
    assert slugify("---!!!") == ""
