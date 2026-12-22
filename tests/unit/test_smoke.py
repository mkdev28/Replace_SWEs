import importlib


def test_h9_packages_importable() -> None:
    """Verify every top-level and harness package in the H9 layout imports cleanly."""
    packages = [
        "backend",
        "backend.harness",
        "backend.harness.loop",
        "backend.harness.adapters",
        "backend.harness.tools",
        "backend.harness.policy",
        "backend.harness.sandbox",
        "backend.harness.context",
        "backend.harness.events",
        "backend.harness.checks",
        "backend.pipeline",
        "backend.api",
        "backend.db",
        "backend.schemas",
    ]
    for pkg in packages:
        mod = importlib.import_module(pkg)
        assert mod is not None
