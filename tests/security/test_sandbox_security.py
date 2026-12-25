import sys
from pathlib import Path

import pytest

from backend.harness.sandbox import DockerSandbox, DockerSandboxConfig, LocalSandbox
from backend.schemas.sandbox import ExecResult


def test_security_network_blocked_by_default(tmp_path: Path) -> None:
    sandbox = DockerSandbox()
    cmd = sandbox.build_run_command(str(tmp_path), "harness-sandbox:latest")

    assert "--network=none" in cmd
    assert not any(arg.startswith("--publish") or arg == "-p" for arg in cmd)

    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "docker" / "sandbox.Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE " not in dockerfile.upper()


def test_security_host_secrets_not_forwarded_to_docker_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_host_key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-host-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-value")

    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_dotenv_secret\n", encoding="utf-8")

    seen: list[list[str]] = []

    def fake_runner(cmd: list[str], timeout_s: int) -> ExecResult:
        seen.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            return ExecResult(exit_code=0, stdout="cid_sec\n", stderr="")
        return ExecResult(exit_code=0, stdout="ok\n", stderr="")

    sandbox = DockerSandbox(runner=fake_runner)
    sandbox.start(str(tmp_path), "harness-sandbox:latest")
    sandbox.exec(["pytest", "-q"], timeout_s=10)
    sandbox.stop()

    for cmd in seen:
        joined = " ".join(cmd)
        assert "gsk_super_secret_host_key" not in joined
        assert "sk-super-secret-host-key" not in joined
        assert "aws-secret-value" not in joined
        assert "-e" not in cmd
        assert "--env" not in cmd
        assert "--env-file" not in cmd

    run_cmd = seen[0]
    assert any(arg.endswith(":/workspace/.env:ro") for arg in run_cmd)


def test_security_cpu_memory_pids_and_readonly_rootfs_enforced(tmp_path: Path) -> None:
    (tmp_path / "tests" / "protected").mkdir(parents=True)
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / "policies").mkdir()

    sandbox = DockerSandbox()
    cmd = sandbox.build_run_command(str(tmp_path), "harness-sandbox:latest")

    assert "--cpus=1.0" in cmd
    assert "--memory=512m" in cmd
    assert "--pids-limit=64" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "--user" in cmd and "10001:10001" in cmd

    tmpfs_idx = cmd.index("--tmpfs")
    tmpfs_spec = cmd[tmpfs_idx + 1]
    assert tmpfs_spec.startswith("/tmp:")
    assert "noexec" in tmpfs_spec
    assert "nosuid" in tmpfs_spec

    joined = " ".join(cmd)
    assert ":/workspace/tests/protected:ro" in joined
    assert ":/workspace/.github:ro" in joined
    assert ":/workspace/policies:ro" in joined


def test_security_protected_path_traversal_and_absolute_rejected(tmp_path: Path) -> None:
    for bad_path in ("../outside", "/etc/passwd"):
        sandbox = DockerSandbox(DockerSandboxConfig(protected_paths=(bad_path,)))
        with pytest.raises(ValueError):
            sandbox.build_run_command(str(tmp_path), "harness-sandbox:latest")


def test_security_runaway_process_timeout_and_cleanup(tmp_path: Path) -> None:
    # 1. LocalSandbox kills real runaway subprocess on timeout
    local = LocalSandbox()
    local.start(str(tmp_path))
    try:
        res = local.exec([sys.executable, "-c", "import time; time.sleep(10)"], timeout_s=1)
        assert res.timed_out is True
        assert res.exit_code == -1
        assert res.duration_s < 5.0
    finally:
        local.stop()

    # 2. DockerSandbox propagates timed_out=True and force-removes container on stop()
    seen: list[list[str]] = []

    def fake_runner(cmd: list[str], timeout_s: int) -> ExecResult:
        seen.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            return ExecResult(exit_code=0, stdout="cid_runaway\n", stderr="")
        if cmd[:2] == ["docker", "exec"]:
            return ExecResult(exit_code=-1, stdout="", stderr="timed out", timed_out=True)
        return ExecResult(exit_code=0, stdout="", stderr="")

    docker_sb = DockerSandbox(runner=fake_runner)
    docker_sb.start(str(tmp_path), "harness-sandbox:latest")
    exec_res = docker_sb.exec(["python", "-c", "while True: pass"], timeout_s=1)
    assert exec_res.timed_out is True
    assert exec_res.exit_code == -1

    docker_sb.stop()
    assert seen[-1] == ["docker", "rm", "-f", "cid_runaway"]
