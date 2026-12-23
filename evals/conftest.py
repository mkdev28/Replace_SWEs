from pathlib import Path

_EVALS_ROOT = Path(__file__).resolve().parent


def pytest_ignore_collect(collection_path: Path, config: object) -> bool:
    """Prevent root pytest from collecting buggy eval repos or hidden tests directly."""
    del config
    try:
        rel = collection_path.resolve().relative_to(_EVALS_ROOT)
    except ValueError:
        return False
    return bool(rel.parts) and rel.parts[0] in {"repos", "hidden"}
