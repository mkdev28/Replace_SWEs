from pathlib import Path

from backend.harness.tools.read import MAX_LINES, ReadInput, ReadTool


def test_read_file_and_line_range(tmp_path: Path) -> None:
    f = tmp_path / "sample.py"
    f.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")

    tool = ReadTool()
    full = tool.run(ReadInput(path="sample.py"), str(tmp_path))
    assert full.ok is True
    assert "1: alpha" in full.output
    assert "4: delta" in full.output

    sliced = tool.run(
        ReadInput(path="sample.py", start_line=2, end_line=3),
        str(tmp_path),
    )
    assert sliced.ok is True
    assert sliced.output == "2: beta\n3: gamma"


def test_read_truncates_long_file_with_notice(tmp_path: Path) -> None:
    f = tmp_path / "big.txt"
    f.write_text("\n".join(f"line {i}" for i in range(MAX_LINES + 25)), encoding="utf-8")

    res = ReadTool().run(ReadInput(path="big.txt"), str(tmp_path))
    assert res.ok is True
    assert "truncated" in res.output


def test_read_directory_and_missing_file(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.txt").write_text("hi", encoding="utf-8")

    dir_res = ReadTool().run(ReadInput(path="."), str(tmp_path))
    assert dir_res.ok is True
    assert dir_res.output == "sub/\nb.txt"

    miss = ReadTool().run(ReadInput(path="missing.py"), str(tmp_path))
    assert miss.ok is False
    assert "not found" in miss.output.lower()


def test_read_refuses_outside_workspace_and_symlink_escape(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    tool = ReadTool()
    res_trav = tool.run(ReadInput(path="../secret.txt"), str(ws))
    assert res_trav.ok is False
    assert "outside the workspace" in res_trav.output

    res_abs = tool.run(ReadInput(path=str(outside)), str(ws))
    assert res_abs.ok is False
    assert "outside the workspace" in res_abs.output

    link = ws / "escape.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        return
    res_link = tool.run(ReadInput(path="escape.txt"), str(ws))
    assert res_link.ok is False
    assert "outside the workspace" in res_link.output
