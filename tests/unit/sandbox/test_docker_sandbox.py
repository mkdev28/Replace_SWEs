from pathlib import Path


def test_dockerfile_and_network_doc_exist() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    dockerfile = (repo_root / "docker" / "sandbox.Dockerfile").read_text(encoding="utf-8")
    assert "USER 10001:10001" in dockerfile
    assert "pytest" in dockerfile
    assert "ruff" in dockerfile

    doc = (repo_root / "docs" / "sandbox-network.md").read_text(encoding="utf-8")
    assert "--network=none" in doc
    assert "pip install" in doc
