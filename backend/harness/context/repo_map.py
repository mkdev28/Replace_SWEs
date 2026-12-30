import ast
import os
from pathlib import Path

from backend.harness.tools.path_guard import DEFAULT_SKIP_DIRS, is_safe_workspace_file


def _extract_python_symbols(file_path: Path) -> list[str]:
    """Return top-level class/def/async def names from a Python file, or [] on error."""
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return []

    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            symbols.append(f"class {node.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(f"def {node.name}")
    return symbols


def _format_entry(rel_posix: str, file_path: Path) -> str:
    if file_path.suffix == ".py":
        symbols = _extract_python_symbols(file_path)
        if symbols:
            return f"{rel_posix}: {', '.join(symbols)}"
    return rel_posix


def build_repo_map(
    workspace: str | Path,
    *,
    max_chars: int = 4000,
    max_files: int = 200,
) -> str:
    """Build a deterministic, budget-bounded repo map of files and Python symbols."""
    if max_chars <= 0 or max_files <= 0:
        return ""

    ws_root = Path(workspace).resolve()
    if not ws_root.is_dir():
        return ""

    safe_files: list[tuple[str, Path]] = []
    for root_dir, dirnames, filenames in os.walk(ws_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_SKIP_DIRS)
        for name in sorted(filenames):
            candidate = Path(root_dir) / name
            if not is_safe_workspace_file(candidate, ws_root):
                continue
            rel = candidate.relative_to(ws_root).as_posix()
            safe_files.append((rel, candidate))

    safe_files.sort(key=lambda item: item[0])

    lines: list[str] = []
    used_chars = 0
    truncated = False

    for idx, (rel, path) in enumerate(safe_files):
        if idx >= max_files:
            truncated = True
            break
        entry = _format_entry(rel, path)
        added = len(entry) if not lines else len(entry) + 1
        if used_chars + added > max_chars:
            truncated = True
            break
        lines.append(entry)
        used_chars += added

    if not truncated:
        return "\n".join(lines)

    notice = "... [repo map truncated]"
    if not lines:
        return notice[:max_chars]

    while lines:
        candidate = "\n".join([*lines, notice])
        if len(candidate) <= max_chars:
            return candidate
        lines.pop()
    return notice[:max_chars]
