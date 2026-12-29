import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop import ResumeError, rebuild_loop_state, resume_run, run_agent
from backend.harness.loop.runner import NUDGE_MESSAGE, RunContext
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


def test_git_workspace_reopen_preserves_base_commit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    wt_dir = tmp_path / "wt"

    ws1 = GitWorkspace.create(repo, "run_reopen_1", worktree_dir=wt_dir)
    orig_base = ws1.base_commit
    (ws1.worktree_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    ws1.commit("step 1")

    ws2 = GitWorkspace.reopen(
        repo,
        "run_reopen_1",
        worktree_dir=wt_dir,
        base_commit=orig_base,
    )
    try:
        assert ws2.base_commit == orig_base
        assert ws2.branch == ws1.branch
        assert ws2.diff().changed_files == ["app.py"]
    finally:
        ws2.cleanup(force=True)


def test_read_events_tolerates_truncated_last_line_only(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger = JsonlEventLogger(log_path, run_id="r_trunc")
    logger.emit("session_started", {"step": 0})
    logger.emit("model_call", {"step": 1})

    # Append a half-written JSON line as if crashed mid-flush
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write('{"run_id":"r_trunc","step":1,"ts":"2026')

    events = read_events(log_path)
    assert len(events) == 2
    assert events[-1].kind == EventKind.MODEL_CALL

    # Mid-file corruption must still raise
    bad_path = tmp_path / "corrupt.jsonl"
    bad_path.write_text(
        '{"corrupt": true}\n' + log_path.read_text(encoding="utf-8").splitlines()[0] + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        read_events(bad_path)


def test_resume_drops_wiped_tool_results_with_fresh_git_workspace(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    wt_dir = tmp_path / "wt"
    log_path = tmp_path / "logs" / "events.jsonl"

    cfg = AgentConfig(
        name="developer",
        model="fake",
        prompt="Be helpful.",
        tools=["write", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=6, token_cap=10_000, wall_seconds=60),
        checks=[],
        output_model="FinishOutput",
    )
    inputs = _TaskInput()

    ws1 = GitWorkspace.create(repo, "run_wipe_1", worktree_dir=wt_dir)
    orig_base = ws1.base_commit
    read_files = {(ws1.worktree_path / "app.py").resolve()}

    class _Step2WriteThenCrashAdapter:
        def __init__(self) -> None:
            self.n = 0

        def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> ModelReply:
            self.n += 1
            if self.n == 1:
                return ModelReply(
                    text="Step 1",
                    tool_calls=[ToolCall(id="c1", name="write", args={"path": "app.py", "content": "x = 2\n"})],
                    usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.001),
                    stop_reason="tool_use",
                )
            if self.n == 2:
                # Write a file in step 2; tool_result is logged, then crash on next call before step 2 finishes/checkpoints?
                # Actually write two tool calls in step 2 or crash right after write tool_result in step 2?
                # We can trigger crash inside model call 3 (after step 2? no, step 2 would checkpoint if write succeeded).
                # To simulate crash AFTER tool_result of write but BEFORE checkpoint: raise inside second tool or
                # simulate a log where step 2 write logged tool_result and crashed before step_checkpoint!
                return ModelReply(
                    text="Step 2",
                    tool_calls=[
                        ToolCall(id="c2", name="write", args={"path": "wiped.py", "content": "bad = 1\n"}),
                        ToolCall(id="c3", name="finish", args={"summary": "never"}),
                    ],
                    usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.001),
                    stop_reason="tool_use",
                )
            raise KeyboardInterrupt("crash")

    class _CrashOnFinishCheck:
        def __call__(self, checks: list[str], sandbox: Any) -> list[Any]:
            raise KeyboardInterrupt("killed during check before step_checkpoint")

    logger1 = JsonlEventLogger(log_path, run_id="run_wipe_1", project_id="proj")
    ctx1 = _make_context(_Step2WriteThenCrashAdapter(), logger1, read_files)

    with pytest.raises(KeyboardInterrupt, match="killed during check"):
        run_agent(
            cfg,
            inputs,
            ctx1,
            workspace=str(ws1.worktree_path),
            git_workspace=ws1,
            check_runner=_CrashOnFinishCheck(),
            output_models={"FinishOutput": _FinishOutput},
            run_id="run_wipe_1",
            project_id="proj",
        )
    assert (ws1.worktree_path / "wiped.py").exists()

    # Reopen a fresh GitWorkspace object with original base_commit
    ws2 = GitWorkspace.reopen(repo, "run_wipe_1", worktree_dir=wt_dir, base_commit=orig_base)
    seen_messages: list[list[dict[str, Any]]] = []

    class _InspectingFinishAdapter:
        def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> ModelReply:
            seen_messages.append(list(messages))
            return ModelReply(
                text="Done",
                tool_calls=[ToolCall(id="c4", name="finish", args={"summary": "clean"})],
                usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.001),
                stop_reason="tool_use",
            )

    try:
        logger2 = JsonlEventLogger(log_path, run_id="run_wipe_1", project_id="proj")
        ctx2 = _make_context(_InspectingFinishAdapter(), logger2, read_files)
        res = resume_run(
            log_path,
            cfg,
            inputs,
            ctx2,
            workspace=str(ws2.worktree_path),
            git_workspace=ws2,
            output_models={"FinishOutput": _FinishOutput},
            project_id="proj",
        )
        assert res.status == "done"
        assert not (ws2.worktree_path / "wiped.py").exists()
        assert (ws2.worktree_path / "app.py").read_text(encoding="utf-8") == "x = 2\n"
        # Tool result for wiped.py must NOT be in resumed message history
        history_text = str(seen_messages[0])
        assert "wiped.py" not in history_text
        assert "c2" not in history_text
    finally:
        ws2.cleanup(force=True)


def test_resume_restores_counters_elapsed_time_and_nudge_finish_messages(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    wt_dir = tmp_path / "wt"
    log_path = tmp_path / "logs" / "events.jsonl"

    cfg = AgentConfig(
        name="developer",
        model="fake",
        prompt="Be helpful.",
        tools=["write", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=10, token_cap=10_000, wall_seconds=60, failed_finishes=3),
        checks=[],
        output_model="FinishOutput",
    )
    inputs = _TaskInput()
    now_box = [100.0]

    def fake_clock() -> float:
        return now_box[0]

    ws1 = GitWorkspace.create(repo, "run_cnt_1", worktree_dir=wt_dir)
    orig_base = ws1.base_commit
    read_files = {(ws1.worktree_path / "app.py").resolve()}

    class _NudgeFinishFailCrashAdapter:
        def __init__(self) -> None:
            self.n = 0

        def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> ModelReply:
            self.n += 1
            now_box[0] += 5.0
            if self.n == 1:
                # Triggers nudge
                return ModelReply(text="thinking...", tool_calls=[], usage=Usage(input_tokens=5, output_tokens=2), stop_reason="length")
            if self.n == 2:
                # Triggers finish validation failure (missing 'summary')
                return ModelReply(
                    text="finishing",
                    tool_calls=[ToolCall(id="f1", name="finish", args={})],
                    usage=Usage(input_tokens=5, output_tokens=2),
                    stop_reason="tool_use",
                )
            raise KeyboardInterrupt("kill_after_nudge_and_finish_fail")

    logger1 = JsonlEventLogger(log_path, run_id="run_cnt_1", project_id="proj")
    ctx1 = _make_context(_NudgeFinishFailCrashAdapter(), logger1, read_files)

    with pytest.raises(KeyboardInterrupt, match="kill_after_nudge_and_finish_fail"):
        run_agent(
            cfg,
            inputs,
            ctx1,
            workspace=str(ws1.worktree_path),
            git_workspace=ws1,
            output_models={"FinishOutput": _FinishOutput},
            clock=fake_clock,
            run_id="run_cnt_1",
            project_id="proj",
        )

    ws2 = GitWorkspace.reopen(repo, "run_cnt_1", worktree_dir=wt_dir, base_commit=orig_base)
    try:
        events = read_events(log_path)
        now_box[0] = 500.0
        rebuilt_loop = rebuild_loop_state(events, cfg, inputs, clock=fake_clock)
        assert rebuilt_loop.nudges == 1
        assert rebuilt_loop.failed_finishes == 1
        assert rebuilt_loop.steps == 2
        assert (fake_clock() - rebuilt_loop.started_at) >= 10.0
        msg_contents = [str(m.get("content", "")) for m in rebuilt_loop.messages]
        assert any(NUDGE_MESSAGE in c for c in msg_contents)
        assert any("finish:" in c or "finish output validation failed" in c for c in msg_contents)

        logger2 = JsonlEventLogger(log_path, run_id="run_cnt_1", project_id="proj")
        ctx2 = _make_context(
            FakeModelAdapter(
                [
                    ModelReply(
                        text="Done",
                        tool_calls=[ToolCall(id="f2", name="finish", args={"summary": "ok"})],
                        usage=Usage(input_tokens=5, output_tokens=2),
                        stop_reason="tool_use",
                    )
                ]
            ),
            logger2,
            read_files,
        )
        res = resume_run(
            log_path,
            cfg,
            inputs,
            ctx2,
            workspace=str(ws2.worktree_path),
            git_workspace=ws2,
            output_models={"FinishOutput": _FinishOutput},
            clock=fake_clock,
            project_id="proj",
        )
        assert res.status == "done"
    finally:
        ws2.cleanup(force=True)


def test_resume_without_checkpoint_restores_to_base_commit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    wt_dir = tmp_path / "wt"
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

    ws1 = GitWorkspace.create(repo, "run_nocp_1", worktree_dir=wt_dir)
    orig_base = ws1.base_commit
    read_files = {(ws1.worktree_path / "app.py").resolve()}

    class _DirtyBeforeCheckpointAdapter:
        def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> ModelReply:
            (ws1.worktree_path / "app.py").write_text("x = 999\n", encoding="utf-8")
            (ws1.worktree_path / "untracked.py").write_text("dirty = 1\n", encoding="utf-8")
            raise KeyboardInterrupt("killed_before_any_checkpoint")

    logger1 = JsonlEventLogger(log_path, run_id="run_nocp_1", project_id="proj")
    ctx1 = _make_context(_DirtyBeforeCheckpointAdapter(), logger1, read_files)

    with pytest.raises(KeyboardInterrupt, match="killed_before_any_checkpoint"):
        run_agent(
            cfg,
            inputs,
            ctx1,
            workspace=str(ws1.worktree_path),
            git_workspace=ws1,
            output_models={"FinishOutput": _FinishOutput},
            run_id="run_nocp_1",
            project_id="proj",
        )

    assert (ws1.worktree_path / "untracked.py").exists()

    ws2 = GitWorkspace.reopen(repo, "run_nocp_1", worktree_dir=wt_dir, base_commit=orig_base)
    try:
        logger2 = JsonlEventLogger(log_path, run_id="run_nocp_1", project_id="proj")
        ctx2 = _make_context(
            FakeModelAdapter(
                [
                    ModelReply(
                        text="Done",
                        tool_calls=[ToolCall(id="f1", name="finish", args={"summary": "clean"})],
                        usage=Usage(input_tokens=5, output_tokens=2),
                        stop_reason="tool_use",
                    )
                ]
            ),
            logger2,
            read_files,
        )
        res = resume_run(
            log_path,
            cfg,
            inputs,
            ctx2,
            workspace=str(ws2.worktree_path),
            git_workspace=ws2,
            output_models={"FinishOutput": _FinishOutput},
            project_id="proj",
        )
        assert res.status == "done"
        assert (ws2.worktree_path / "app.py").read_text(encoding="utf-8") == "x = 1\n"
        assert not (ws2.worktree_path / "untracked.py").exists()
    finally:
        ws2.cleanup(force=True)


def test_resume_uses_last_step_checkpoint_ignoring_compact_and_resume(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    wt_dir = tmp_path / "worktrees"
    log_path = tmp_path / "run.jsonl"
    _init_git_repo(repo)

    ws1 = GitWorkspace.create(repo, "run_cp_filter", worktree_dir=wt_dir)
    orig_base = ws1.base_commit
    (ws1.worktree_path / "app.py").write_text("x = 42\n", encoding="utf-8")
    step_commit = ws1.commit("step 1")

    logger = JsonlEventLogger(log_path, run_id="run_cp_filter", project_id="proj")
    logger.emit("session_started", {"task_id": "t1"})
    logger.emit(
        "model_call",
        {"step": 1, "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.0},
    )
    logger.emit(
        "checkpoint",
        {
            "stage": "step_checkpoint",
            "step": 1,
            "commit": step_commit,
            "changed_files": ["app.py"],
            "loop_state": {"steps": 1, "total_tokens": 15, "elapsed_s": 1.0},
        },
    )
    # Later compact & resume checkpoints lack commit/changed_files and must be ignored.
    logger.emit("checkpoint", {"stage": "compact", "step": 1, "before_tokens": 100})
    logger.emit("checkpoint", {"stage": "resume", "step": 1, "from_step": 1})
    logger.emit("limit", {"reason": "wall_seconds", "step": 1})

    ws2 = GitWorkspace.reopen(repo, "run_cp_filter", worktree_dir=wt_dir, base_commit=orig_base)
    try:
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
        res = resume_run(
            log_path,
            cfg,
            _TaskInput(),
            _make_context(
                FakeModelAdapter(
                    [
                        ModelReply(
                            text="Done",
                            tool_calls=[
                                ToolCall(id="f_cp", name="finish", args={"summary": "ok"})
                            ],
                            usage=Usage(input_tokens=5, output_tokens=2),
                            stop_reason="tool_use",
                        )
                    ]
                ),
                logger,
                {(ws2.worktree_path / "app.py").resolve()},
            ),
            workspace=str(ws2.worktree_path),
            git_workspace=ws2,
            output_models={"FinishOutput": _FinishOutput},
            project_id="proj",
        )
        assert res.status == "done"
        assert (ws2.worktree_path / "app.py").read_text(encoding="utf-8") == "x = 42\n"
        assert "app.py" in res.changed_files
    finally:
        ws2.cleanup(force=True)
