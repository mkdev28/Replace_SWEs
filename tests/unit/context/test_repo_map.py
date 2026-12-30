import os
from pathlib import Path

import pytest

from backend.harness.context.repo_map import build_repo_map


def _try_symlink(link_path: Path, target_path: Path) -> None:
    try:
        link_path.symlink_to(target_path)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"OS does not allow creating symlinks: {exc}")


def test_repo_map_extracts_python_symbols_and_skips_ignored_dirs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text(
        "class Engine:\n    pass\n\ndef run_task():\n    return 1\n\nasync def fetch():\n    return 2\n",
        encoding="utf-8",
    )
    (ws / "README.md").write_text("# Docs\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"\x00\x01")

    repo_map = build_repo_map(ws)
    assert "README.md" in repo_map
    assert "src/app.py: class Engine, def run_task, def fetch" in repo_map
    assert ".git/config" not in repo_map
    assert "__pycache__" not in repo_map


def test_repo_map_enforces_max_chars_and_max_files_budgets(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    for idx in range(25):
        (ws / "pkg" / f"mod_{idx:02d}.py").write_text(
            f"def func_{idx}_alpha():\n    pass\n\ndef func_{idx}_beta():\n    pass\n",
            encoding="utf-8",
        )

    small = build_repo_map(ws, max_chars=220)
    assert len(small) <= 220
    assert "truncated" in small

    tiny = build_repo_map(ws, max_chars=12)
    assert len(tiny) <= 12

    by_files = build_repo_map(ws, max_chars=5000, max_files=3)
    assert "truncated" in by_files
    assert "pkg/mod_00.py" in by_files
    assert "pkg/mod_03.py" not in by_files


def test_repo_map_handles_bad_encoding_syntax_error_and_unreadable_py(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bad_utf8.py").write_bytes(b"\xff\xfe\xfa\xfb def broken(): pass\n")
    (ws / "syntax_err.py").write_text("def broken(:\n", encoding="utf-8")
    unreadable = ws / "unreadable.py"
    unreadable.write_text("def hidden():\n    pass\n", encoding="utf-8")
    try:
        os.chmod(unreadable, 0o000)
        repo_map = build_repo_map(ws)
    finally:
        os.chmod(unreadable, 0o644)

    assert "bad_utf8.py" in repo_map
    assert "syntax_err.py" in repo_map
    assert "unreadable.py" in repo_map


def test_repo_map_skips_symlinks_pointing_outside_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("def secret_fn():\n    pass\n", encoding="utf-8")
    (ws / "inside.py").write_text("def inside_fn():\n    pass\n", encoding="utf-8")
    _try_symlink(ws / "escape.py", outside)

    repo_map = build_repo_map(ws)
    assert "inside.py: def inside_fn" in repo_map
    assert "escape.py" not in repo_map
    assert "secret_fn" not in repo_map
