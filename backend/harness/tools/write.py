from pathlib import Path

from pydantic import BaseModel, Field

from backend.harness.tools.edit import check_python_syntax_warning
from backend.harness.tools.path_guard import resolve_workspace_path
from backend.schemas.tool import ToolResult


class WriteInput(BaseModel):
    """Input arguments for the write tool."""

    path: str = Field(min_length=1, description="Relative path for the new file.")
    content: str = Field(description="Full text content to write.")


class WriteTool:
    """Create a new file, or overwrite an existing file if it was read in this run."""

    name = "write"
    description = (
        "Create a new file with the given content, or overwrite an existing file "
        "only if it was already read in this run."
    )
    input_model = WriteInput

    def __init__(self, read_files: set[Path] | None = None) -> None:
        self._read_files: set[Path] = (
            {p.resolve() for p in read_files} if read_files is not None else set()
        )

    def record_read(self, path: Path) -> None:
        """Record a resolved workspace file path as read in this run."""
        self._read_files.add(path.resolve())

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, WriteInput)
        try:
            target = resolve_workspace_path(workspace, args.path)
        except ValueError as exc:
            return ToolResult(ok=False, output=str(exc))

        if target.exists():
            if target.is_dir():
                return ToolResult(
                    ok=False,
                    output=f"Path '{args.path}' already exists and is a directory.",
                )
            if target.resolve() not in self._read_files:
                return ToolResult(
                    ok=False,
                    output=(
                        f"Path '{args.path}' already exists; "
                        "read it first in this run or use edit instead."
                    ),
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
        prev_text: str | None = None
        if target.exists() and target.is_file() and args.path.endswith(".py"):
            try:
                prev_text = target.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                prev_text = None

        target.write_bytes(args.content.encode("utf-8"))
        output = f"Wrote {len(args.content)} chars to '{args.path}'."
        warning = check_python_syntax_warning(args.path, args.content, prev_text=prev_text)
        if warning is not None:
            output = f"{output}\n{warning}"
        return ToolResult(ok=True, output=output)
