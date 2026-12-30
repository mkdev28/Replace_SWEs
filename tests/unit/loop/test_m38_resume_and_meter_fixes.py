from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.cli import run_cli
from backend.harness.context.compaction import CompactionConfig, write_plan_file
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.resume import rebuild_loop_state, resume_run
from backend.harness.loop.runner import run_agent
from backend.harness.replay import replay_run
from backend.harness.sandbox.git_workspace import (
    GitWorkspace,
    reopen_workspace_from_events,
)
from backend.harness.state import rebuild_run_state
from backend.harness.tools import Dispatcher, ReadTool, ToolRegistry, WriteTool
from backend.harness.tools.finish import FinishTool
from backend.harness.usage import ModelPrice, PriceTable
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext
from backend.schemas.state import RunState
from tests.unit.loop.fakes import FakePolicy, TaskInput, make_config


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
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_cli_completed_log_has_single_done_event(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_text("hello\n", encoding="utf-8")
    log_file = tmp_path / "cli_run.jsonl"

    rc = run_cli(
        [
            "--task",
            "Inspect workspace",
            "--workspace",
            str(ws),
            "--log-file",
            str(log_file),
            "--fake",
        ]
    )
    assert rc == 0
    events = read_events(log_file)
    done_events = [e for e in events if e.kind == EventKind.DONE]
    assert len(done_events) == 1
    rebuilt = rebuild_run_state(events)
    assert rebuilt.state == RunState.COMPLETED


def test_checkpoint_snapshot_uses_injected_clock_and_restores_call_counts(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    ws = GitWorkspace.create(repo, "run_clock_1", worktree_dir=tmp_path / "wt")
    try:
        log_path = tmp_path / "clock.jsonl"
        logger = JsonlEventLogger(log_path, run_id="run_clock_1", project_id="p1")
        ticks = iter([1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0])
        reg = ToolRegistry()
        reg.register(ReadTool())
        reg.register(WriteTool())
        reg.register(FinishTool())

        adapter = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[
                        ToolCall(
                            id="w1",
                            name="write",
                            args={"path": "new.py", "content": "x = 2\n"},
                        )
                    ],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    stop_reason="tool_calls",
                ),
                ModelReply(
                    tool_calls=[
                        ToolCall(
                            id="f1",
                            name="finish",
                            args={
                                "run_id": "run_clock_1",
                                "task_id": "t1",
                                "status": "done",
                                "summary": "updated",
                            },
                        )
                    ],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    stop_reason="tool_calls",
                ),
            ]
        )
        res = run_agent(
            make_config(tools=["read", "write", "finish"], limits=Limits(max_steps=5)),
            TaskInput(),
            RunContext(model=adapter, tools=Dispatcher(reg), policy=FakePolicy(), events=logger),
            workspace=str(ws.worktree_path),
            git_workspace=ws,
            clock=lambda: next(ticks, 1005.0),
            run_id="run_clock_1",
            project_id="p1",
        )
        assert res.status == "done"
        events = read_events(log_path)
        step_cps = [
            e
            for e in events
            if e.kind == EventKind.CHECKPOINT and e.data.get("stage") == "step_checkpoint"
        ]
        assert len(step_cps) == 1
        snap = step_cps[0].data["loop_state"]
        assert snap["elapsed_s"] < 50.0
        assert isinstance(snap["call_result_counts"], dict)
        assert len(snap["call_result_counts"]) == 1

        rebuilt_loop = rebuild_loop_state(
            events,
            make_config(tools=["read", "write", "finish"]),
            TaskInput(),
            clock=lambda: 2000.0,
        )
        assert rebuilt_loop.call_result_counts == snap["call_result_counts"]
    finally:
        ws.cleanup(force=True)


def test_split_input_output_tokens_and_alias_price_lookup_on_resume(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    log_path = tmp_path / "meter.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_meter", project_id="p1")
    prices = PriceTable(
        usd_to_inr=95.0,
        models={
            "openai/gpt-oss-20b": ModelPrice(input_per_1m_usd=100.0, output_per_1m_usd=1000.0)
        },
    )
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())

    cfg = AgentConfig(
        name="developer",
        model="cheap-coder",
        prompt="Be concise.",
        tools=["read", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=1, token_cap=10_000, cost_cap_usd=0.05),
        checks=[],
        output_model="FinishOutput",
    )
    (ws / "a.txt").write_text("hi\n", encoding="utf-8")
    res1 = run_agent(
        cfg,
        TaskInput(),
        RunContext(
            model=FakeModelAdapter(
                [
                    ModelReply(
                        tool_calls=[ToolCall(id="r1", name="read", args={"path": "a.txt"})],
                        usage=Usage(input_tokens=100, output_tokens=10),
                        stop_reason="tool_calls",
                    )
                ]
            ),
            tools=Dispatcher(reg),
            policy=FakePolicy(),
            events=logger,
        ),
        workspace=str(ws),
        prices=prices,
        run_id="run_meter",
        project_id="p1",
    )
    assert res1.status == "blocked"

    events = read_events(log_path)
    state = rebuild_loop_state(events, cfg, TaskInput(), has_git_workspace=False)
    assert state.input_tokens == 100
    assert state.output_tokens == 10
    assert state.total_tokens == 110


def test_reopen_workspace_from_events_uses_session_started_base_commit(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    wt_dir = tmp_path / "wt"
    ws1 = GitWorkspace.create(repo, "run_reopen_ev", worktree_dir=wt_dir)
    orig_base = ws1.base_commit
    (ws1.worktree_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    ws1.commit("step 1")

    log_path = tmp_path / "reopen.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_reopen_ev", project_id="p1")
    logger.emit("session_started", {"base_commit": orig_base}, step=0)
    events = read_events(log_path)

    ws2 = reopen_workspace_from_events(
        repo,
        "run_reopen_ev",
        events,
        worktree_dir=ws1.worktree_path,
    )
    try:
        assert ws2.base_commit == orig_base
    finally:
        ws2.cleanup(force=True)


def test_resume_restores_compact_progress_note_and_replay_forwards_compaction(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")
    progress_file = write_plan_file(
        tmp_path / "progress.md",
        "## Progress Note (Compacted History)\n- Step 1 edited a.txt",
    )
    log_path = tmp_path / "compact_resume.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_cmp", project_id="p1")
    logger.emit("session_started", {"task_id": "t1"}, step=0)
    logger.emit(
        "checkpoint",
        {"stage": "compact", "step": 2, "progress_file": str(progress_file)},
        step=2,
    )
    logger.emit("limit", {"step": 2, "reason": "wall_seconds"}, step=2)

    cfg = make_config(tools=["read", "finish"], limits=Limits(max_steps=5))
    events = read_events(log_path)
    state = rebuild_loop_state(events, cfg, TaskInput(), has_git_workspace=False)
    assert any("Step 1 edited a.txt" in str(m.get("content", "")) for m in state.messages)

    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())
    res = resume_run(
        log_path,
        cfg,
        TaskInput(),
        RunContext(
            model=FakeModelAdapter(
                [
                    ModelReply(
                        tool_calls=[
                            ToolCall(
                                id="f1",
                                name="finish",
                                args={
                                    "run_id": "run_cmp",
                                    "task_id": "t1",
                                    "status": "done",
                                    "summary": "done",
                                },
                            )
                        ],
                        usage=Usage(input_tokens=10, output_tokens=5),
                        stop_reason="tool_calls",
                    )
                ]
            ),
            tools=Dispatcher(reg),
            policy=FakePolicy(),
            events=logger,
        ),
        workspace=str(ws),
        project_id="p1",
    )
    assert res.status == "done"

    class _ReplayOut(BaseModel):
        summary: str

    replay_res = replay_run(
        log_path,
        cfg,
        TaskInput(),
        tools=Dispatcher(reg),
        policy=FakePolicy(),
        workspace=str(ws),
        compaction=CompactionConfig(context_window_tokens=6000),
        prices=PriceTable(
            usd_to_inr=95.0,
            models={"fake": ModelPrice(input_per_1m_usd=0.0, output_per_1m_usd=0.0)},
        ),
    )
    assert replay_res.replay_run_id == "run_cmp_replay"
    assert json.loads(replay_res.model_dump_json())["replay_run_id"] == "run_cmp_replay"
