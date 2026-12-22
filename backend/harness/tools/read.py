from pathlib import Path

from pydantic import BaseModel, Field

from backend.harness.tools.path_guard import resolve_workspace_path
from backend.schemas.tool import ToolResult

MAX_LINES = 200
MAX_CHARS = 8000
MAX_DIR_ENTRIES = 200


class ReadInput(BaseModel):
    """Input arguments for the read tool."""

    path: str = Field(default=".", description="Relative file or directory path.")
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)


def _list_directory(target: Path) -> ToolResult:
    entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    shown = entries[:MAX_DIR_ENTRIES]
    lines = [f"{p.name}/" if p.is_dir() else p.name for p in shown]
    if len(entries) > MAX_DIR_ENTRIES:
        lines.append(
            f"... truncated ({len(entries) - MAX_DIR_ENTRIES} more entries; narrow path)."
        )
    return ToolResult(ok=True, output="\n".join(lines) if lines else "(empty directory)")


def _read_file(target: Path, start_line: int | None, end_line: int | None) -> ToolResult:
    if start_line is not None and end_line is not None and end_line < start_line:
        return ToolResult(
            ok=False,
            output=f"end_line ({end_line}) must be >= start_line ({start_line}).",
        )

    all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(all_lines)
    if total == 0:
        return ToolResult(ok=True, output="(empty file)")

    start_idx = (start_line - 1) if start_line is not None else 0
    end_idx = min(end_line, total) if end_line is not None else total
    if start_idx >= total:
        return ToolResult(
            ok=False,
            output=f"start_line ({start_line}) exceeds file length ({total} lines).",
        )

    selected = all_lines[start_idx:end_idx]
    truncated_reason = ""
    if len(selected) > MAX_LINES:
        selected = selected[:MAX_LINES]
        truncated_reason = (
            f"showing lines {start_idx + 1}-{start_idx + MAX_LINES} of {total}; "
            "pass start_line/end_line to read more."
        )

    numbered = [f"{start_idx + 1 + i}: {line}" for i, line in enumerate(selected)]
    output = "\n".join(numbered)
    if len(output) > MAX_CHARS:
        output = output[:MAX_CHARS]
        truncated_reason = (
            f"output exceeded {MAX_CHARS} chars; pass a smaller start_line/end_line range."
        )

    if truncated_reason:
        output = f"{output}\n... [truncated: {truncated_reason}]"
    return ToolResult(ok=True, output=output)


class ReadTool:
    """Read a file with numbered lines or list a directory inside the workspace."""

    name = "read"
    description = "Read a file (with optional start_line/end_line) or list a directory."
    input_model = ReadInput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, ReadInput)
        try:
            target = resolve_workspace_path(workspace, args.path)
        except ValueError as exc:
            return ToolResult(ok=False, output=str(exc))

        if not target.exists():
            return ToolResult(ok=False, output=f"Path not found: '{args.path}'.")
        if target.is_dir():
            return _list_directory(target)
        return _read_file(target, args.start_line, args.end_line)
