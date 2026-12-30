import os
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", "node_modules"}
)
DEFAULT_SECRET_DENY_PATTERNS: tuple[str, ...] = (
    "**/.env",
    "**/.env.*",
    "**/*.pem",
)


def resolve_workspace_path(workspace: str, raw_path: str) -> Path:
    """Resolve raw_path inside workspace, refusing traversal or symlink escapes."""
    root = Path(workspace).resolve()
    candidate = Path(raw_path)
    target = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if not target.is_relative_to(root):
        raise ValueError(
            f"Path '{raw_path}' resolves outside the workspace and is not allowed."
        )
    return target


def _matches_any_pattern(rel_posix: str, patterns: Iterable[str]) -> bool:
    posix = PurePosixPath(rel_posix)
    for pat in patterns:
        if posix.match(pat):
            return True
        if pat.startswith("**/") and posix.match(pat[3:]):
            return True
    return False


def is_safe_workspace_file(
    file_path: Path,
    ws_root: Path,
    *,
    deny_patterns: tuple[str, ...] = DEFAULT_SECRET_DENY_PATTERNS,
) -> bool:
    """Return True iff `file_path` and its resolved target stay inside `ws_root` and aren't denied."""
    root = ws_root.resolve()
    try:
        resolved = file_path.resolve(strict=False)
    except OSError:
        return False
    if not resolved.is_relative_to(root):
        return False
    if not resolved.is_file():
        return False

    try:
        own_abs = file_path if file_path.is_absolute() else root / file_path
        own_rel = own_abs.relative_to(root).as_posix()
        target_rel = resolved.relative_to(root).as_posix()
    except ValueError:
        return False

    if _matches_any_pattern(own_rel, deny_patterns):
        return False
    return not _matches_any_pattern(target_rel, deny_patterns)


def iter_safe_workspace_files(
    target: Path,
    ws_root: Path,
    *,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
    deny_patterns: tuple[str, ...] = DEFAULT_SECRET_DENY_PATTERNS,
) -> list[Path]:
    """Walk `target` inside `ws_root`, skipping ignored dirs, outside symlinks, and secret files."""
    root = ws_root.resolve()
    if target.is_file() or target.is_symlink():
        return (
            [target]
            if is_safe_workspace_file(target, root, deny_patterns=deny_patterns)
            else []
        )

    files: list[Path] = []
    for root_dir, dirnames, filenames in os.walk(target, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for name in sorted(filenames):
            candidate = Path(root_dir) / name
            if is_safe_workspace_file(candidate, root, deny_patterns=deny_patterns):
                files.append(candidate)
    return files
