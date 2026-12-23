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
