from pathlib import Path

import pytest

from backend.harness.tools import (
    Dispatcher,
    EditInput,
    EditTool,
    ToolRegistry,
    WriteTool,
)
from backend.schemas.model import ToolCall
from backend.schemas.tool import Tool


def test_edit_replaces_exact_unique_match_preserving_crlf(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_bytes(b"def f():\r\n    return 0\r\n")

    tool = EditTool()
    assert isinstance(tool, Tool)
    res = tool.run(
        EditInput(path="app.py", old_text="    return 0", new_text="    return 1"),
        str(tmp_path),
    )
    assert res.ok is True
    assert target.read_bytes() == b"def f():\r\n    return 1\r\n"


def test_edit_fails_clearly_on_zero_or_multiple_matches(tmp_path: Path) -> None:
    target = tmp_path / "dup.py"
    target.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")

    tool = EditTool()
    zero = tool.run(
        EditInput(path="dup.py", old_text="z = 3", new_text="z = 4"),
        str(tmp_path),
    )
    assert zero.ok is False
    assert "not found" in zero.output

    multi = tool.run(
        EditInput(path="dup.py", old_text="x = 1", new_text="x = 9"),
        str(tmp_path),
    )
    assert multi.ok is False
    assert "matched 2 places" in multi.output
    assert target.read_text(encoding="utf-8") == "x = 1\ny = 2\nx = 1\n"


def test_edit_refuses_missing_file_and_directory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    tool = EditTool()

    miss = tool.run(EditInput(path="missing.py", old_text="a", new_text="b"), str(tmp_path))
    assert miss.ok is False
    assert "not found" in miss.output.lower()

    is_dir = tool.run(EditInput(path="sub", old_text="a", new_text="b"), str(tmp_path))
    assert is_dir.ok is False
    assert "directory" in is_dir.output.lower()


def test_edit_refuses_outside_workspace_and_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret = 1", encoding="utf-8")

    tool = EditTool()
    res_trav = tool.run(
        EditInput(path="../secret.txt", old_text="1", new_text="2"),
        str(ws),
    )
    assert res_trav.ok is False
    assert "outside the workspace" in res_trav.output

    link = ws / "escape.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape.txt":
                return outside
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    res_link = tool.run(
        EditInput(path="escape.txt", old_text="1", new_text="2"),
        str(ws),
    )
    assert res_link.ok is False
    assert "outside the workspace" in res_link.output
    assert outside.read_text(encoding="utf-8") == "secret = 1"


def test_write_and_edit_work_through_registry_and_dispatcher(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(WriteTool())
    registry.register(EditTool())
    dispatcher = Dispatcher(registry)

    w_res = dispatcher.run(
        ToolCall(id="c1", name="write", args={"path": "hello.py", "content": "x = 1\n"}),
        str(tmp_path),
    )
    assert w_res.ok is True

    e_res = dispatcher.run(
        ToolCall(
            id="c2",
            name="edit",
            args={"path": "hello.py", "old_text": "x = 1", "new_text": "x = 2"},
        ),
        str(tmp_path),
    )
    assert e_res.ok is True
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x = 2\n"


def test_edit_rejects_identical_old_and_new_text(tmp_path: Path) -> None:
    target = tmp_path / "pricing.py"
    original = (
        "def apply_discount(price: float, percent: float) -> float:\n"
        "return round(price - (price * percent / 100), 2)\n"
    )
    target.write_text(original, encoding="utf-8")

    tool = EditTool()
    res = tool.run(
        EditInput(
            path="pricing.py",
            old_text="return round(price - (price * percent / 100), 2)",
            new_text="return round(price - (price * percent / 100), 2)",
        ),
        str(tmp_path),
    )
    assert res.ok is False
    assert "identical" in res.output.lower()
    assert "Updated" not in res.output
    assert target.read_text(encoding="utf-8") == original


def test_edit_returns_changed_lines_with_surrounding_context(tmp_path: Path) -> None:
    target = tmp_path / "pricing.py"
    target.write_text(
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Apply a percentage discount (0-100) and round to 2 decimals."""\n'
        "    if price < 0:\n"
        '        raise ValueError("price must be >= 0")\n'
        "    if not 0 <= percent <= 100:\n"
        '        raise ValueError("percent must be between 0 and 100")\n'
        "    return round(price - (percent / 100), 2)\n",
        encoding="utf-8",
    )

    tool = EditTool()
    res = tool.run(
        EditInput(
            path="pricing.py",
            old_text="    return round(price - (percent / 100), 2)",
            new_text="return round(price - (price * percent / 100), 2)",
        ),
        str(tmp_path),
    )
    assert res.ok is True
    assert "Updated 'pricing.py'." in res.output
    assert "5:     if not 0 <= percent <= 100:" in res.output
    assert '6:         raise ValueError("percent must be between 0 and 100")' in res.output
    assert "7: return round(price - (price * percent / 100), 2)" in res.output


def test_edit_syntax_warning_on_broken_python_and_already_broken(tmp_path: Path) -> None:
    target = tmp_path / "pagination.py"
    target.write_text(
        "def paginate(items, page, page_size):\n"
        "    start = (page - 1) * page_size\n"
        "    end = start + page_size - 1\n"
        "    return items[start:end]\n",
        encoding="utf-8",
    )

    tool = EditTool()
    broken = tool.run(
        EditInput(
            path="pagination.py",
            old_text="    end = start + page_size - 1",
            new_text="end = start + page_size",
        ),
        str(tmp_path),
    )
    assert broken.ok is True
    # Change is saved (no rollback, no auto-fix)
    assert "\nend = start + page_size\n" in target.read_text(encoding="utf-8")
    assert "WARNING: pagination.py no longer parses:" in broken.output
    assert "IndentationError" in broken.output
    assert "line 4" in broken.output
    assert "'    return items[start:end]'" in broken.output
    assert "Fix this before running tests." in broken.output

    # Editing an already-broken .py file notes it was already broken before the edit
    still_broken = tool.run(
        EditInput(
            path="pagination.py",
            old_text="end = start + page_size",
            new_text="end = start + page_size + 0",
        ),
        str(tmp_path),
    )
    assert still_broken.ok is True
    assert "already had a syntax error before this edit" in still_broken.output


def test_edit_valid_python_and_non_python_emit_no_syntax_warning(tmp_path: Path) -> None:
    py_file = tmp_path / "ok.py"
    py_file.write_text("def f():\n    return 1\n", encoding="utf-8")
    tool = EditTool()
    res_py = tool.run(
        EditInput(path="ok.py", old_text="    return 1", new_text="    return 2"),
        str(tmp_path),
    )
    assert res_py.ok is True
    assert "WARNING:" not in res_py.output

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("def broken(:\n", encoding="utf-8")
    res_txt = tool.run(
        EditInput(path="notes.txt", old_text="def broken(:", new_text="class oops(:"),
        str(tmp_path),
    )
    assert res_txt.ok is True
    assert "WARNING:" not in res_txt.output


def test_edit_warns_on_return_outside_function() -> None:
    from backend.harness.tools.edit import check_python_syntax_warning

    code = (
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Apply a percentage discount."""\n'
        "return round(price * (1 - percent / 100), 2)\n"
    )
    warning = check_python_syntax_warning("src/pricing.py", code)
    assert warning is not None
    assert "WARNING: src/pricing.py no longer parses:" in warning
    assert "SyntaxError" in warning
    assert "'return' outside function" in warning
    assert "line 3" in warning


def test_edit_rejects_diff_contamination_without_modifying_file(tmp_path: Path) -> None:
    target = tmp_path / "limiter.py"
    original = "def allow(x: int) -> bool:\n    return x > 0\n"
    original_bytes = original.encode("utf-8")
    target.write_bytes(original_bytes)

    tool = EditTool()
    res = tool.run(
        EditInput(
            path="limiter.py",
            old_text="    return x > 0",
            new_text="    # check\n+    return x >= 0",
        ),
        str(tmp_path),
    )
    assert res.ok is False
    assert "unified-diff" in res.output
    assert "left unchanged" in res.output
    assert target.read_bytes() == original_bytes


def test_edit_noop_identical_text_has_helpful_next_step(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    original_bytes = b"x = 1\n"
    target.write_bytes(original_bytes)

    res = EditTool().run(
        EditInput(path="a.py", old_text="x = 1", new_text="x = 1"),
        str(tmp_path),
    )
    assert res.ok is False
    assert "identical" in res.output
    assert "run tests or call finish" in res.output
    assert target.read_bytes() == original_bytes
