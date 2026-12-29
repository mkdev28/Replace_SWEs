import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop import ResumeError, resume_run, run_agent
from backend.harness.loop.runner import RunContext
from backend.harness.memory.fake import FakeMemoryStore
from backend.harness.sandbox.git_workspace import GitWorkspace
from backend.harness.state import rebuild_run_state
from backend.harness.tools import Dispatcher, ToolRegistry
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.write import WriteTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.sandbox import ExecResult
from backend.schemas.state import RunState


def _init_git_repo(repo_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(repo_path),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=str(repo_path),
        check=True,
        capture_output=True,
    )
    (repo_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_path), check=True, capture_output=True)


def test_git_workspace_restore_wipes_post_checkpoint_changes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    ws = GitWorkspace.create(repo, "run_restore_1")
    try:
        (ws.worktree_path / "app.py").write_text("x = 2\n", encoding="utf-8")
        checkpoint_sha = ws.commit("checkpoint step 1")

        # Simulate post-checkpoint dirty edit and untracked file before crash
        (ws.worktree_path / "app.py").write_text("x = 999\n", encoding="utf-8")
        (ws.worktree_path / "partial.py").write_text("broken\n", encoding="utf-8")

        ws.restore(checkpoint_sha)
        assert (ws.worktree_path / "app.py").read_text(encoding="utf-8") == "x = 2\n"
        assert not (ws.worktree_path / "partial.py").exists()
    finally:
        ws.cleanup(force=True)


def test_jsonl_logger_position_tracks_appends_across_reopen(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger1 = JsonlEventLogger(log_path, run_id="run_pos", project_id="proj")
    assert logger1.position == 0
    logger1.emit("session_started", {"step": 0})
    logger1.emit("model_call", {"step": 1})
    assert logger1.position == 2

    logger2 = JsonlEventLogger(log_path, run_id="run_pos", project_id="proj")
    assert logger2.position == 2
    logger2.emit("done", {"step": 1})
    assert logger2.position == 3
    assert len(read_events(log_path)) == 3


class _TaskInput(BaseModel):
    task_id: str = "t1"
    task: str = "Update app.py and finish."


class _FinishOutput(BaseModel):
    summary: str


class _AllowAllPolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


class _NoopSandbox:
    def start(self, workspace: str, image: str) -> None:
        pass

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        return ExecResult(exit_code=0, stdout="", stderr="")

    def stop(self) -> None:
        pass


class _CrashingStep2Adapter:
    """Completes step 1, then simulates a process kill on step 2."""

    def __init__(self, worktree_path: Path) -> None:
        self._calls = 0
        self._worktree = worktree_path

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> ModelReply:
        self._calls += 1
        if self._calls == 1:
            return ModelReply(
                text="Updating app.py",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write",
                        args={"path": "app.py", "content": "x = 2\n"},
                    )
                ],
                usage=Usage(input_tokens=20, output_tokens=10, cost_usd=0.001),
                stop_reason="tool_use",
            )
        # Leave dirty uncommitted state behind before crashing
        (self._worktree / "dirty_crash.py").write_text("corrupt = True\n", encoding="utf-8")
        raise KeyboardInterrupt("SIGKILL simulated")


def _make_context(
    model: Any,
    logger: JsonlEventLogger,
    read_files: set[Path],
) -> RunContext:
    reg = ToolRegistry()
    reg.register(WriteTool(read_files=read_files))  # type: ignore[arg-type]
    reg.register(FinishTool(_FinishOutput))  # type: ignore[arg-type]
    return RunContext(
        model=model,
        tools=Dispatcher(reg),
        policy=_AllowAllPolicy(),
        sandbox=_NoopSandbox(),
        memory=FakeMemoryStore(),
        events=logger,
    )


def test_killed_run_resumes_from_checkpoint_and_finishes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    log_path = tmp_path / "logs" / "events.jsonl"
    cfg = AgentConfig(
        name="developer",
        model="fake",
        prompt="Be helpful.",
        tools=["write", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=5, token_cap=10_000, wall_seconds=60),
        checks=[],
        output_model="FinishOutput",
    )
    inputs = _TaskInput()

    ws = GitWorkspace.create(repo, "run_crash_1")
    try:
        read_files = {(ws.worktree_path / "app.py").resolve()}
        logger1 = JsonlEventLogger(log_path, run_id="run_crash_1", project_id="proj")
        ctx1 = _make_context(_CrashingStep2Adapter(ws.worktree_path), logger1, read_files)

        with pytest.raises(KeyboardInterrupt, match="SIGKILL simulated"):
            run_agent(
                cfg,
                inputs,
                ctx1,
                workspace=str(ws.worktree_path),
                git_workspace=ws,
                output_models={"FinishOutput": _FinishOutput},
                run_id="run_crash_1",
                project_id="proj",
            )

        # Dirty file exists before resume; step 1 checkpoint was recorded
        assert (ws.worktree_path / "dirty_crash.py").exists()
        events_before = read_events(log_path)
        step_checkpoints = [
            ev
            for ev in events_before
            if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "step_checkpoint"
        ]
        assert len(step_checkpoints) == 1
        assert step_checkpoints[0].data["log_position"] > 0

        # Resume from log + checkpoint and finish
        logger2 = JsonlEventLogger(log_path, run_id="run_crash_1", project_id="proj")
        finish_adapter = FakeModelAdapter(
            [
                ModelReply(
                    text="Finishing after resume.",
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="finish",
                            args={"summary": "Resumed and completed."},
                        )
                    ],
                    usage=Usage(input_tokens=15, output_tokens=8, cost_usd=0.0005),
                    stop_reason="tool_use",
                )
            ]
        )
        ctx2 = _make_context(finish_adapter, logger2, read_files)

        res = resume_run(
            log_path,
            cfg,
            inputs,
            ctx2,
            workspace=str(ws.worktree_path),
            git_workspace=ws,
            output_models={"FinishOutput": _FinishOutput},
            project_id="proj",
        )
        assert res.status == "done"
        assert (ws.worktree_path / "app.py").read_text(encoding="utf-8") == "x = 2\n"
        assert not (ws.worktree_path / "dirty_crash.py").exists()

        rebuilt = rebuild_run_state(read_events(log_path))
        assert rebuilt.state == RunState.COMPLETED
        assert rebuilt.input_tokens == 35
        assert rebuilt.output_tokens == 18
    finally:
        ws.cleanup(force=True)


def test_resume_rejects_empty_or_terminal_log(tmp_path: Path) -> None:
    cfg = AgentConfig(
        name="developer",
        model="fake",
        prompt="Be helpful.",
        tools=["write", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=5, token_cap=10_000, wall_seconds=60),
        checks=[],
        output_model="FinishOutput",
    )
    log_path = tmp_path / "empty.jsonl"
    ctx = _make_context(
        FakeModelAdapter([]),
        JsonlEventLogger(log_path, run_id="r1"),
        set(),
    )

    with pytest.raises(ResumeError, match="empty or missing"):
        resume_run(log_path, cfg, _TaskInput(), ctx)

    logger = JsonlEventLogger(log_path, run_id="r1")
    logger.emit("session_started", {"step": 0})
    logger.emit("done", {"step": 1, "status": "completed"})
    with pytest.raises(ResumeError, match="terminal state"):
        resume_run(log_path, cfg, _TaskInput(), ctx)
