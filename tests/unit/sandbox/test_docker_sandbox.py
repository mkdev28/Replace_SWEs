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


import pytest

from backend.harness.sandbox import DockerSandbox, DockerSandboxConfig
from backend.schemas.sandbox import ExecResult, Sandbox


def test_docker_sandbox_satisfies_protocol() -> None:
    assert isinstance(DockerSandbox(), Sandbox)


def test_build_run_command_enforces_hardening_and_ro_protected_mounts(
    tmp_path: Path,
) -> None:
    (tmp_path / "tests" / "protected").mkdir(parents=True)
    (tmp_path / "policies").mkdir()
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")

    sandbox = DockerSandbox()
    cmd = sandbox.build_run_command(str(tmp_path), "harness-sandbox:latest")

    assert cmd[:3] == ["docker", "run", "-d"]
    assert "--read-only" in cmd
    assert "--user" in cmd and "10001:10001" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "--network=none" in cmd
    assert "--cpus=1.0" in cmd
    assert "--memory=512m" in cmd
    assert "--pids-limit=64" in cmd

    joined = " ".join(cmd)
    assert f"{tmp_path.resolve()}:/workspace:rw" in joined
    assert f"{(tmp_path / 'tests' / 'protected').resolve()}:/workspace/tests/protected:ro" in joined
    assert f"{(tmp_path / 'policies').resolve()}:/workspace/policies:ro" in joined
    assert f"{(tmp_path / '.env').resolve()}:/workspace/.env:ro" in joined
    assert "/workspace/.github:ro" not in joined


def test_build_run_command_rejects_protected_path_escape(tmp_path: Path) -> None:
    sandbox = DockerSandbox(DockerSandboxConfig(protected_paths=("../outside",)))
    with pytest.raises(ValueError, match="escapes workspace"):
        sandbox.build_run_command(str(tmp_path), "harness-sandbox:latest")


def test_docker_sandbox_lifecycle_with_fake_runner(tmp_path: Path) -> None:
    seen: list[tuple[list[str], int]] = []

    def fake_runner(cmd: list[str], timeout_s: int) -> ExecResult:
        seen.append((cmd, timeout_s))
        if cmd[:2] == ["docker", "run"]:
            return ExecResult(exit_code=0, stdout="cid_123\n", stderr="")
        if cmd[:2] == ["docker", "exec"]:
            return ExecResult(exit_code=0, stdout="ok\n", stderr="")
        return ExecResult(exit_code=0, stdout="", stderr="")

    sandbox = DockerSandbox(runner=fake_runner)
    sandbox.start(str(tmp_path), "harness-sandbox:latest")
    assert sandbox.container_id == "cid_123"

    res = sandbox.exec(["pytest", "-q"], timeout_s=15)
    assert res.exit_code == 0
    assert res.stdout == "ok\n"
    assert seen[1][0] == ["docker", "exec", "-w", "/workspace", "cid_123", "pytest", "-q"]
    assert seen[1][1] == 15

    sandbox.stop()
    assert sandbox.container_id is None
    assert seen[2][0] == ["docker", "rm", "-f", "cid_123"]


def test_docker_sandbox_exec_before_start_raises() -> None:
    sandbox = DockerSandbox()
    with pytest.raises(RuntimeError, match="not started"):
        sandbox.exec(["echo", "hi"], timeout_s=5)
