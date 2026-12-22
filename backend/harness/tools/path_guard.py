from pathlib import Path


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
