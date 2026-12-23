from pydantic import BaseModel, Field

from backend.harness.tools.path_guard import resolve_workspace_path
from backend.schemas.tool import ToolResult


class WriteInput(BaseModel):
    """Input arguments for the write tool."""

    path: str = Field(min_length=1, description="Relative path for the new file.")
    content: str = Field(description="Full text content to write.")


class WriteTool:
    """Create a new file inside the workspace; refuses to overwrite existing files."""

    name = "write"
    description = "Create a new file with the given content (fails if it already exists)."
    input_model = WriteInput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, WriteInput)
        try:
            target = resolve_workspace_path(workspace, args.path)
        except ValueError as exc:
            return ToolResult(ok=False, output=str(exc))

        if target.exists():
            return ToolResult(
                ok=False,
                output=f"Path '{args.path}' already exists; use edit instead.",
            )

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except (FileExistsError, NotADirectoryError):
            return ToolResult(
                ok=False,
                output=(
                    f"Cannot create parent directory for '{args.path}': "
                    "a regular file already exists along that path."
                ),
            )
        target.write_bytes(args.content.encode("utf-8"))
        return ToolResult(
            ok=True,
            output=f"Wrote {len(args.content)} chars to '{args.path}'.",
        )
