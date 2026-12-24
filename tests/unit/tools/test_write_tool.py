from pathlib import Path

import pytest

from backend.harness.tools.write import WriteInput, WriteTool
from backend.schemas.tool import Tool


def test_write_creates_new_file_and_parent_dirs(tmp_path: Path) -> None:
    tool = WriteTool()
    assert isinstance(tool, Tool)

    res = tool.run(WriteInput(path="src/pkg/app.py", content="print('hi')\n"), str(tmp_path))
    assert res.ok is True
    assert (tmp_path / "src/pkg/app.py").read_text(encoding="utf-8") == "print('hi')\n"


def test_write_refuses_existing_file_and_directory(tmp_path: Path) -> None:
    existing = tmp_path / "existing.py"
    existing.write_text("keep me", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    tool = WriteTool()
    res_file = tool.run(WriteInput(path="existing.py", content="overwrite"), str(tmp_path))
    assert res_file.ok is False
    assert "already exists" in res_file.output
    assert existing.read_text(encoding="utf-8") == "keep me"

    res_dir = tool.run(WriteInput(path="subdir", content="x"), str(tmp_path))
    assert res_dir.ok is False
    assert "already exists" in res_dir.output


def test_write_refuses_outside_workspace_and_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched", encoding="utf-8")

    tool = WriteTool()
    res_trav = tool.run(WriteInput(path="../outside.txt", content="pwn"), str(ws))
    assert res_trav.ok is False
    assert "outside the workspace" in res_trav.output
    assert outside.read_text(encoding="utf-8") == "untouched"

    res_abs = tool.run(WriteInput(path=str(outside), content="pwn"), str(ws))
    assert res_abs.ok is False
    assert "outside the workspace" in res_abs.output

    link = ws / "escape_dir"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape.txt":
                return outside
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)
        res_link = tool.run(WriteInput(path="escape.txt", content="pwn"), str(ws))
    else:
        res_link = tool.run(WriteInput(path="escape_dir/outside.txt", content="pwn"), str(ws))

    assert res_link.ok is False
    assert "outside the workspace" in res_link.output
    assert outside.read_text(encoding="utf-8") == "untouched"


def test_write_overwrites_existing_file_only_after_read_in_same_run(tmp_path: Path) -> None:
    from backend.harness.tools import Dispatcher, ReadTool, ToolRegistry
    from backend.schemas.model import ToolCall

    target = tmp_path / "src" / "pricing.py"
    target.parent.mkdir(parents=True)
    target.write_text("return round(price - (price * percent / 100), 2)\n", encoding="utf-8")

    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(WriteTool())
    dispatcher = Dispatcher(registry)

    # Blocked before read in this run.
    before = dispatcher.run(
        ToolCall(
            id="w1",
            name="write",
            args={"path": "src/pricing.py", "content": "    return 80.0\n"},
        ),
        str(tmp_path),
    )
    assert before.ok is False
    assert "read it first" in before.output

    # Allowed after reading the file in this run.
    read_res = dispatcher.run(
        ToolCall(id="r1", name="read", args={"path": "src/pricing.py"}),
        str(tmp_path),
    )
    assert read_res.ok is True

    after = dispatcher.run(
        ToolCall(
            id="w2",
            name="write",
            args={"path": "src/pricing.py", "content": "    return 80.0\n"},
        ),
        str(tmp_path),
    )
    assert after.ok is True
    assert target.read_text(encoding="utf-8") == "    return 80.0\n"

    # Protected paths (outside workspace / symlink escape) remain blocked even if recorded.
    outside = tmp_path / "outside.py"
    outside.write_text("secret\n", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    wt = WriteTool(read_files={outside})
    trav = wt.run(WriteInput(path="../outside.py", content="pwn"), str(ws))
    assert trav.ok is False
    assert "outside the workspace" in trav.output
    assert outside.read_text(encoding="utf-8") == "secret\n"


def test_write_warns_on_invalid_python_and_skips_non_python(tmp_path: Path) -> None:
    tool = WriteTool()
    bad_py = tool.run(
        WriteInput(path="broken.py", content="def f():\nreturn 1\n"),
        str(tmp_path),
    )
    assert bad_py.ok is True
    assert (tmp_path / "broken.py").read_text(encoding="utf-8") == "def f():\nreturn 1\n"
    assert "WARNING: broken.py no longer parses:" in bad_py.output
    assert "IndentationError" in bad_py.output
    assert "line 2" in bad_py.output
    assert "'return 1'" in bad_py.output

    good_py = tool.run(
        WriteInput(path="good.py", content="def f():\n    return 1\n"),
        str(tmp_path),
    )
    assert good_py.ok is True
    assert "WARNING:" not in good_py.output

    non_py = tool.run(
        WriteInput(path="notes.md", content="def broken(:\n"),
        str(tmp_path),
    )
    assert non_py.ok is True
    assert "WARNING:" not in non_py.output
