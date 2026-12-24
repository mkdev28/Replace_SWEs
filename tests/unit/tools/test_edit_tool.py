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
    assert "SyntaxError" in res.output
