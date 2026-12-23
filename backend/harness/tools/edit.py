from pydantic import BaseModel, Field

from backend.harness.tools.path_guard import resolve_workspace_path
from backend.schemas.tool import ToolResult


class EditInput(BaseModel):
    """Input arguments for the exact-text edit tool."""

    path: str = Field(min_length=1, description="Relative path to the file to edit.")
    old_text: str = Field(min_length=1, description="Exact text to replace (must match once).")
    new_text: str = Field(description="Replacement text.")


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

        updated = content.replace(args.old_text, args.new_text, 1)
        target.write_bytes(updated.encode("utf-8"))
        return ToolResult(ok=True, output=f"Updated '{args.path}'.")
