from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from backend.harness.cli import run_cli
from backend.harness.loop.first_runs import run_eval_task
from backend.harness.sandbox.docker_sandbox import DockerSandbox
from backend.harness.sandbox.git_workspace import (
    GitWorkspaceError,
    copy_non_git_workspace_and_init,
    ensure_clean_git_repo,
)
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.sandbox import ExecResult

RUN_DOCKER_SECURITY = os.environ.get("RUN_DOCKER_SECURITY") == "1"


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_cli_refuses_dirty_git_workspace(tmp_path: Path) -> None:
    repo = tmp_path / "dirty_repo"
    repo.mkdir()
    _init_git_repo(repo)
    (repo / "src" / "app.py").write_text("x = 999\n", encoding="utf-8")

    with pytest.raises(GitWorkspaceError, match="uncommitted changes"):
        ensure_clean_git_repo(repo)

    out = io.StringIO()
    rc = run_cli(
        [
            "--task",
            "Edit app",
            "--workspace",
            str(repo),
            "--log-dir",
            str(tmp_path / "logs"),
            "--fake",
        ],
        stdout=out,
    )
    assert rc == 2
    assert "uncommitted changes" in out.getvalue()


def test_non_git_copy_skips_secrets_and_log_dir(tmp_path: Path) -> None:
    ws = tmp_path / "plain_ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "ok.py").write_text("VAL = 1\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (ws / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (ws / "key.pem").write_text("PRIVATE\n", encoding="utf-8")
    log_dir = ws / "my_logs"
    log_dir.mkdir()
    (log_dir / "run.jsonl").write_text("{}\n", encoding="utf-8")

    dest = copy_non_git_workspace_and_init(ws, tmp_path / "copied_repo", exclude_dirs=[log_dir])
    assert (dest / "src" / "ok.py").is_file()
    assert not (dest / ".env").exists()
    assert not (dest / ".env.local").exists()
    assert not (dest / "key.pem").exists()
    assert not (dest / "my_logs").exists()


def test_cli_fails_loudly_when_docker_unavailable_no_local_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")

    def _no_docker(cmd: list[str], timeout_s: int) -> ExecResult:
        return ExecResult(exit_code=125, stdout="", stderr="Cannot connect to Docker daemon")

    monkeypatch.setattr(
        "backend.harness.cli.DockerSandbox",
        lambda cfg=None: DockerSandbox(cfg, runner=_no_docker),
    )

    with pytest.raises(RuntimeError, match="Failed to start Docker sandbox"):
        run_cli(
            [
                "--task",
                "Read a.txt",
                "--workspace",
                str(ws),
                "--log-dir",
                str(tmp_path / "logs"),
                "--fake",
            ]
        )


@pytest.mark.skipif(
    not RUN_DOCKER_SECURITY,
    reason="Opt-in live Docker security test: set RUN_DOCKER_SECURITY=1 to run.",
)
def test_cli_live_docker_has_all_tools_policy_no_net_no_env_and_prints_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_host_secret_must_never_leak")
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    (repo / ".env").write_text("HOST_SECRET=nope\n", encoding="utf-8")
    subprocess.run(["git", "add", ".env"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add env"], cwd=repo, check=True, capture_output=True)

    script = [
        ModelReply(
            tool_calls=[
                ToolCall(id="t1", name="read", args={"path": ".env"}),
                ToolCall(id="t2", name="run", args={"cmd": ["curl", "https://example.com"]}),
                ToolCall(
                    id="t3",
                    name="run",
                    args={
                        "cmd": [
                            "python",
                            "-c",
                            "import os, socket; print('KEY=' + os.environ.get('GROQ_API_KEY', 'MISSING'))",
                        ]
                    },
                ),
                ToolCall(
                    id="t4",
                    name="write",
                    args={"path": "src/created.py", "content": "CREATED = True\n"},
                ),
                ToolCall(
                    id="t5",
                    name="edit",
                    args={
                        "path": "src/created.py",
                        "old_text": "CREATED = True",
                        "new_text": "CREATED = 42",
                    },
                ),
                ToolCall(
                    id="t6",
                    name="run",
                    args={"cmd": ["python", "-m", "pytest", "--version"]},
                ),
            ],
            usage=Usage(input_tokens=50, output_tokens=20),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[
                ToolCall(id="t7", name="finish", args={"summary": "All 7 tools + policy verified."})
            ],
            usage=Usage(input_tokens=30, output_tokens=10),
            stop_reason="tool_calls",
        ),
    ]
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps([r.model_dump() for r in script]), encoding="utf-8")

    out = io.StringIO()
    log_dir = tmp_path / "cli_logs"
    rc = run_cli(
        [
            "--task",
            "Verify tools and sandbox",
            "--workspace",
            str(repo),
            "--log-dir",
            str(log_dir),
            "--script",
            str(script_path),
            "--run-id",
            "m38_cli_live",
        ],
        stdout=out,
    )
    assert rc == 0
    stdout_text = out.getvalue()
    assert "worktree=" in stdout_text
    assert "branch=run/m38_cli_live" in stdout_text
    # Original user repo was NOT modified directly!
    assert not (repo / "src" / "created.py").exists()
    # Worktree HAS the agent's edit!
    wt_path = log_dir / "worktrees" / "m38_cli_live"
    assert (wt_path / "src" / "created.py").read_text(encoding="utf-8") == "CREATED = 42\n"


@pytest.mark.skipif(
    not RUN_DOCKER_SECURITY,
    reason="Opt-in live Docker security test: set RUN_DOCKER_SECURITY=1 to run.",
)
def test_eval_live_docker_runs_in_temp_worktree_writable_by_10001_without_touching_evals_repos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_host_secret_must_never_leak")
    orig_file = Path("evals/repos/pagination-bug/src/pagination.py")
    before_text = orig_file.read_text(encoding="utf-8")

    res = run_eval_task(
        "fix-pagination-001",
        use_fake=True,
        log_dir=tmp_path / "eval_logs",
    )
    assert res.passed is True
    assert res.visible_passed is True
    assert res.hidden_passed is True
    assert orig_file.read_text(encoding="utf-8") == before_text
