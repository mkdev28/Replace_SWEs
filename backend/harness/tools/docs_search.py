import re
from pathlib import Path

from pydantic import BaseModel, Field

from backend.harness.tools.path_guard import (
    iter_safe_workspace_files,
    resolve_workspace_path,
)
from backend.schemas.tool import ToolResult

DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".rst", ".txt"})
MAX_LINE_CHARS = 200
MAX_OUTPUT_CHARS = 4000


class DocsSearchInput(BaseModel):
    """Input arguments for the docs_search tool."""

    pattern: str = Field(min_length=1, description="Regex pattern to search in docs.")
    path: str = Field(default=".", description="Relative file or directory to search.")
    max_hits: int = Field(default=50, ge=1, le=200)


def _is_binary(path: Path) -> bool:
    try:
        chunk = path.read_bytes()[:1024]
    except OSError:
        return True
    return b"\x00" in chunk


def _clip_line(line: str, max_chars: int = MAX_LINE_CHARS) -> str:
    if len(line) <= max_chars:
        return line
    if max_chars <= 3:
        return line[:max_chars]
    return f"{line[: max_chars - 3]}..."


class DocsSearchTool:
    """Search project documentation files (*.md, *.rst, *.txt) inside the workspace."""

    name = "docs_search"
    description = "Search documentation files (*.md, *.rst, *.txt) for a regex pattern; returns file:line hits."
    input_model = DocsSearchInput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, DocsSearchInput)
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
        used_chars = 0
        truncated_reason = ""

        for file_path in iter_safe_workspace_files(target, ws_root):
            if file_path.suffix.lower() not in DOC_EXTENSIONS:
                continue
            if _is_binary(file_path):
                continue
            rel = file_path.relative_to(ws_root).as_posix()
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if not regex.search(line):
                    continue
                entry = f"{rel}:{line_no}: {_clip_line(line, MAX_LINE_CHARS)}"
                notice = f"... [truncated; narrow path or pattern (max_hits={args.max_hits})]"
                added = len(entry) if not hits else len(entry) + 1
                if used_chars + added + 1 + len(notice) > MAX_OUTPUT_CHARS:
                    if not hits:
                        budget = max(0, MAX_OUTPUT_CHARS - len(notice) - 1)
                        if budget > 0:
                            hits.append(entry[:budget])
                    truncated_reason = notice
                    break
                hits.append(entry)
                used_chars += added
                if len(hits) >= args.max_hits:
                    truncated_reason = notice
                    break
            if truncated_reason:
                break

        if not hits and not truncated_reason:
            return ToolResult(ok=True, output="No matches found.")
        if truncated_reason:
            hits.append(truncated_reason)
        output = "\n".join(hits)
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS]
        return ToolResult(ok=True, output=output)
