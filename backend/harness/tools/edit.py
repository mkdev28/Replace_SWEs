from pathlib import Path

from pydantic import BaseModel, Field

from backend.harness.tools.path_guard import resolve_workspace_path
from backend.schemas.tool import ToolResult


def _python_syntax_warning(target: Path, text: str) -> str:
    if target.suffix != ".py":
        return ""
    try:
        compile(text, str(target), "exec")
    except SyntaxError as exc:
        line_info = f" at line {exc.lineno}" if exc.lineno else ""
        return (
            f"\nWarning: {type(exc).__name__}{line_info}: {exc.msg}. "
            "Check indentation and fix it with edit."
        )
    return ""


class EditInput(BaseModel):
    """Input arguments for the exact-text edit tool."""

    path: str = Field(min_length=1, description="Relative path to the file to edit.")
    old_text: str = Field(min_length=1, description="Exact text to replace (must match once).")
    new_text: str = Field(description="Replacement text.")


def _format_edit_context(
    updated: str,
    start_offset: int,
    new_text: str,
    *,
    context_lines: int = 2,
) -> str:
    lines = updated.splitlines()
    if not lines:
        return ""
    start_line = updated[:start_offset].count("\n") + 1
    end_line = start_line + new_text.count("\n")
    win_start = max(1, start_line - context_lines)
    win_end = min(len(lines), end_line + context_lines)
    return "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(win_start, win_end + 1))


class EditTool:
    """Replace an exact unique substring in an existing workspace file."""

    name = "edit"
    description = "Edit an existing file by replacing an exact unique old_text with new_text."
    input_model = EditInput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, EditInput)
        try:
            target = resolve_workspace_path(workspace, args.path)
        except ValueError as exc:
            return ToolResult(ok=False, output=str(exc))

        if not target.exists():
            return ToolResult(ok=False, output=f"Path not found: '{args.path}'.")
        if target.is_dir():
            return ToolResult(ok=False, output=f"Path '{args.path}' is a directory.")
        if args.old_text == args.new_text:
            syntax_note = ""
            if target.suffix == ".py":
                syntax_note = _python_syntax_warning(
                    target, target.read_bytes().decode("utf-8")
                )
            return ToolResult(
                ok=False,
                output=(
                    f"No changes made to '{args.path}': "
                    f"old_text and new_text are identical.{syntax_note}"
                ),
            )

        content = target.read_bytes().decode("utf-8")
        count = content.count(args.old_text)
        if count == 0:
            return ToolResult(
                ok=False,
                output=(
                    f"old_text not found in '{args.path}'; "
                    "check exact whitespace and indentation."
                ),
            )
        if count > 1:
            return ToolResult(
                ok=False,
                output=(
                    f"old_text matched {count} places in '{args.path}'; "
                    "add surrounding lines to make it unique."
                ),
            )

        start_offset = content.index(args.old_text)
        updated = content.replace(args.old_text, args.new_text, 1)
        target.write_bytes(updated.encode("utf-8"))
        snippet = _format_edit_context(updated, start_offset, args.new_text)
        output = f"Updated '{args.path}'.\n{snippet}" if snippet else f"Updated '{args.path}'."
        output += _python_syntax_warning(target, updated)
        return ToolResult(ok=True, output=output)
