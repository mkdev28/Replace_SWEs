import re
from pathlib import Path

from pydantic import BaseModel, Field

from backend.harness.tools.path_guard import (
    DEFAULT_SKIP_DIRS,
    iter_safe_workspace_files,
    resolve_workspace_path,
)
from backend.schemas.tool import ToolResult

SKIP_DIRS = set(DEFAULT_SKIP_DIRS)


class SearchInput(BaseModel):
    """Input arguments for the search tool."""

    pattern: str = Field(min_length=1, description="Regex pattern to search for.")
    path: str = Field(default=".", description="Relative file or directory to search.")
    max_hits: int = Field(default=50, ge=1, le=200)


def _iter_files(target: Path, ws_root: Path | None = None) -> list[Path]:
    root = ws_root if ws_root is not None else target
    return iter_safe_workspace_files(target, root, skip_dirs=frozenset(SKIP_DIRS))


def _is_binary(path: Path) -> bool:
    try:
        chunk = path.read_bytes()[:1024]
    except OSError:
        return True
    return b"\x00" in chunk


class SearchTool:
    """Search for a regex pattern in files inside the workspace."""

    name = "search"
    description = "Search workspace files for a regex pattern; returns file:line hits."
    input_model = SearchInput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, SearchInput)
        try:
            target = resolve_workspace_path(workspace, args.path)
        except ValueError as exc:
            return ToolResult(ok=False, output=str(exc))

        if not target.exists():
            return ToolResult(ok=False, output=f"Path not found: '{args.path}'.")

        try:
            regex = re.compile(args.pattern)
        except re.error as exc:
            return ToolResult(
                ok=False,
                output=f"Invalid regex pattern '{args.pattern}': {exc}",
            )

        ws_root = Path(workspace).resolve()
        hits: list[str] = []
        truncated = False

        for file_path in iter_safe_workspace_files(target, ws_root):
            if _is_binary(file_path):
                continue
            rel = file_path.relative_to(ws_root).as_posix()
            text = file_path.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{line_no}: {line}")
                    if len(hits) >= args.max_hits:
                        truncated = True
                        break
            if truncated:
                break

        if not hits:
            return ToolResult(ok=True, output="No matches found.")
        if truncated:
            hits.append(
                f"... [truncated at {args.max_hits} hits; narrow path or pattern]"
            )
        return ToolResult(ok=True, output="\n".join(hits))
