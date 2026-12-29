import shutil
from pathlib import Path

import pytest

from backend.harness.sandbox.docker_sandbox import DockerSandbox
from backend.harness.sandbox.local import LocalSandbox, SandboxCrashedError
from backend.schemas.sandbox import ExecResult


def test_local_sandbox_missing_work_dir_raises_and_restart_recovers(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")

    sb = LocalSandbox()
    sb.start(str(ws))
    try:
        assert sb.work_dir is not None
        shutil.rmtree(sb.work_dir)
        with pytest.raises(SandboxCrashedError, match="work_dir missing"):
            sb.exec(["python", "--version"], timeout_s=5)

        sb.restart()
        assert sb.work_dir is not None and sb.work_dir.exists()
        res = sb.exec(["python", "-c", "print('ok')"], timeout_s=5)
        assert res.exit_code == 0
        assert "ok" in res.stdout
    finally:
        sb.stop()


def test_local_sandbox_nonexistent_command_is_not_sandbox_crash(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    sb = LocalSandbox()
    sb.start(str(ws))
    try:
        with pytest.raises(FileNotFoundError):
            sb.exec(["definitely_nonexistent_binary_xyz_123"], timeout_s=5)
    finally:
        sb.stop()


def test_docker_sandbox_crash_detection_and_restart(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[list[str]] = []
    exec_count = 0

    def _fake_runner(cmd: list[str], timeout_s: int) -> ExecResult:
        nonlocal exec_count
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            return ExecResult(exit_code=0, stdout=f"cid_{len(calls)}\n", stderr="", timed_out=False, duration_s=0.1)
        if cmd[:2] == ["docker", "rm"]:
            return ExecResult(exit_code=0, stdout="", stderr="", timed_out=False, duration_s=0.1)
        if cmd[:2] == ["docker", "exec"]:
            exec_count += 1
            if exec_count == 1:
                return ExecResult(
                    exit_code=125,
                    stdout="",
                    stderr="Error response from daemon: No such container: cid_1",
                    timed_out=False,
                    duration_s=0.1,
                )
            return ExecResult(exit_code=0, stdout="ok\n", stderr="", timed_out=False, duration_s=0.1)
        raise AssertionError(f"Unexpected cmd: {cmd}")

    dsb = DockerSandbox(runner=_fake_runner)
    dsb.start(str(ws), "python:3.12-slim")
    with pytest.raises(SandboxCrashedError, match="crashed"):
        dsb.exec(["pytest"], timeout_s=10)

    dsb.restart()
    res = dsb.exec(["pytest"], timeout_s=10)
    assert res.exit_code == 0
    assert "ok" in res.stdout
    run_cmds = [c for c in calls if c[:2] == ["docker", "run"]]
    assert len(run_cmds) == 2
    assert "python:3.12-slim" in run_cmds[1]


@pytest.mark.parametrize("exit_code", [126, 137])
def test_docker_sandbox_exit_126_and_137_check_container_state(
    tmp_path: Path, exit_code: int
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    container_running = True

    def _fake_runner(cmd: list[str], timeout_s: int) -> ExecResult:
        if cmd[:2] == ["docker", "run"]:
            return ExecResult(exit_code=0, stdout="cid_probe\n", stderr="", timed_out=False, duration_s=0.1)
        if cmd[:2] == ["docker", "inspect"]:
            if container_running:
                return ExecResult(exit_code=0, stdout="true\n", stderr="", timed_out=False, duration_s=0.05)
            return ExecResult(exit_code=1, stdout="", stderr="No such container", timed_out=False, duration_s=0.05)
        if cmd[:2] == ["docker", "exec"]:
            return ExecResult(exit_code=exit_code, stdout="", stderr="cmd failed", timed_out=False, duration_s=0.1)
        return ExecResult(exit_code=0, stdout="", stderr="", timed_out=False, duration_s=0.01)

    sb = DockerSandbox(runner=_fake_runner)
    sb.start(str(ws), "python:3.12-slim")

    # Container is still running -> exit 126/137 is returned normally, not a crash.
    res = sb.exec(["./script.sh"], timeout_s=5)
    assert res.exit_code == exit_code

    # Container is gone -> exit 126/137 raises SandboxCrashedError.
    container_running = False
    with pytest.raises(SandboxCrashedError):
        sb.exec(["./script.sh"], timeout_s=5)
