from pathlib import Path

from backend.harness.tools.search import SearchInput, SearchTool


def test_search_finds_matches_and_skips_ignored_dirs(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("hello in git", encoding="utf-8")

    res = SearchTool().run(SearchInput(pattern=r"def \w+"), str(tmp_path))
    assert res.ok is True
    assert "src/app.py:1: def hello():" in res.output
    assert ".git" not in res.output


def test_search_caps_hits_and_handles_no_matches_and_bad_regex(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hit 1\nhit 2\nhit 3\n", encoding="utf-8")

    capped = SearchTool().run(SearchInput(pattern="hit", max_hits=2), str(tmp_path))
    assert capped.ok is True
    assert "truncated at 2 hits" in capped.output

    none = SearchTool().run(SearchInput(pattern="zzz_missing"), str(tmp_path))
    assert none.ok is True
    assert "No matches found" in none.output

    bad = SearchTool().run(SearchInput(pattern="[unclosed"), str(tmp_path))
    assert bad.ok is False
    assert "Invalid regex" in bad.output


def test_search_refuses_outside_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "secret.txt").write_text("password=123", encoding="utf-8")

    res = SearchTool().run(SearchInput(pattern="password", path=".."), str(ws))
    assert res.ok is False
    assert "outside the workspace" in res.output
