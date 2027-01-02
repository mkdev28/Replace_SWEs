import ast

from pydantic import BaseModel, Field

from backend.harness.tools.path_guard import resolve_workspace_path
from backend.schemas.tool import ToolResult


def _has_diff_contamination(old_text: str, new_text: str) -> bool:
    """Detect unified-diff hunk/line markers newly introduced into `new_text`."""
    old_lines = set(old_text.splitlines())
    for line in new_text.splitlines():
        if line in old_lines:
            continue
        stripped = line.lstrip()
        if stripped.startswith("@@ ") and " @@" in stripped:
            return True
        if stripped.startswith(("+ ", "+\t", "- ", "-\t")):
            return True
    return False


def check_python_syntax_warning(
    rel_path: str,
    new_text: str,
    *,
    prev_text: str | None = None,
) -> str | None:
    """Compile a .py file with compile(..., 'exec') (never exec/import) and warn if invalid."""
    if not rel_path.endswith(".py"):
        return None
    try:
        compile(new_text, rel_path, "exec")
    except SyntaxError as exc:
        err_type = type(exc).__name__
        lineno = exc.lineno if exc.lineno is not None else "?"
        lines = new_text.splitlines()
        line_text = ""
        if isinstance(exc.lineno, int) and 1 <= exc.lineno <= len(lines):
            line_text = lines[exc.lineno - 1]
        elif exc.text is not None:
            line_text = exc.text.rstrip("\r\n")

        already_broken = False
        if prev_text is not None:
            try:
                compile(prev_text, rel_path, "exec")
            except SyntaxError:
                already_broken = True

        status_phrase = (
            "still does not parse (file already had a syntax error before this edit)"
            if already_broken
            else "no longer parses"
        )
        msg = f" ({exc.msg})" if exc.msg else ""
        return (
            f"WARNING: {rel_path} {status_phrase}: "
            f"{err_type}{msg} at line {lineno}: {line_text!r}. "
            "Fix this before running tests."
        )
    return None


class EditInput(BaseModel):
    """Input arguments for the exact-text edit tool."""

    path: str = Field(min_length=1, description="Relative path to the file to edit.")
    old_text: str = Field(min_length=1, description="Exact text to replace (must match once).")
    new_text: str = Field(
        description=(
            "Exact literal replacement text (never include unified-diff '+', '-', or '@@' markers)."
        )
    )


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
            return ToolResult(
                ok=False,
                output=(
                    f"No changes made to '{args.path}': "
                    "old_text and new_text are identical. "
                    "If the file is already correct, run tests or call finish."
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
        if args.path.endswith(".py") and _has_diff_contamination(args.old_text, args.new_text):
            try:
                ast.parse(updated, filename=args.path)
            except SyntaxError as exc:
                lineno = exc.lineno if exc.lineno is not None else "?"
                return ToolResult(
                    ok=False,
                    output=(
                        f"Edit rejected for '{args.path}': resulting Python has a SyntaxError "
                        f"at line {lineno} ({exc.msg}) and appears to contain unified-diff "
                        "markers ('+', '-', or '@@'). Strip all leading '+'/'-' diff prefixes "
                        "and retry `edit` with literal code only (do not re-read the unchanged "
                        "file); original file was left unchanged."
                    ),
                )
        target.write_bytes(updated.encode("utf-8"))
        snippet = _format_edit_context(updated, start_offset, args.new_text)
        output = f"Updated '{args.path}'.\n{snippet}" if snippet else f"Updated '{args.path}'."
        warning = check_python_syntax_warning(args.path, updated, prev_text=content)
        if warning is not None:
            output = f"{output}\n{warning}"
        return ToolResult(ok=True, output=output)
