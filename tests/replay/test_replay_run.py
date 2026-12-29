from pathlib import Path

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.events.jsonl import JsonlEventLogger
from backend.harness.loop.runner import run_agent
from backend.harness.memory.fake import FakeMemoryStore
from backend.harness.replay import replay_run
from backend.harness.tools import (
    Dispatcher,
    EditTool,
    ReadTool,
    ToolRegistry,
    WriteTool,
)
from backend.harness.tools.finish import FinishTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext
from backend.schemas.state import RunState


class _TaskInput(BaseModel):
    task_id: str = "task_replay"
    instruction: str = "Create and update hello.py"


class _FinishOutput(BaseModel):
    summary: str


class _AllowAllPolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


def _build_dispatcher() -> Dispatcher:
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(WriteTool())
    reg.register(EditTool())
    reg.register(FinishTool(_FinishOutput))
    return Dispatcher(reg)


def _build_config(*, max_steps: int = 10) -> AgentConfig:
    return AgentConfig(
        name="developer",
        model="fake",
        prompt="Complete the task carefully.",
        tools=["read", "write", "edit", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=max_steps, token_cap=50_000, wall_seconds=60),
        checks=[],
        output_model="RunResult",
    )


def test_replay_completed_run_reaches_same_final_state(tmp_path: Path) -> None:
    orig_ws = tmp_path / "orig_ws"
    replay_ws = tmp_path / "replay_ws"
    orig_ws.mkdir()
    replay_ws.mkdir()

    orig_log = tmp_path / "orig_events.jsonl"
    replay_log = tmp_path / "replay_events.jsonl"

    replies = [
        ModelReply(
            text="Writing hello.py.",
            tool_calls=[
                ToolCall(
                    id="tc1",
                    name="write",
                    args={"path": "hello.py", "content": "def greet():\n    return 'hi'\n"},
                )
            ],
            usage=Usage(input_tokens=40, output_tokens=20, cost_usd=0.002),
            stop_reason="tool_calls",
        ),
        ModelReply(
            text="Updating hello.py.",
            tool_calls=[
                ToolCall(
                    id="tc2",
                    name="edit",
                    args={
                        "path": "hello.py",
                        "old_text": "return 'hi'",
                        "new_text": "return 'hello world'",
                    },
                )
            ],
            usage=Usage(input_tokens=50, output_tokens=15, cost_usd=0.003),
            stop_reason="tool_calls",
        ),
        ModelReply(
            text="All done.",
            tool_calls=[
                ToolCall(id="tc3", name="finish", args={"summary": "Created and updated hello.py"})
            ],
            usage=Usage(input_tokens=30, output_tokens=10, cost_usd=0.001),
            stop_reason="tool_calls",
        ),
    ]

    cfg = _build_config(max_steps=10)
    inputs = _TaskInput()
    orig_ctx = RunContext(
        model=FakeModelAdapter(replies),
        tools=_build_dispatcher(),
        policy=_AllowAllPolicy(),
        memory=FakeMemoryStore(),
        events=JsonlEventLogger(orig_log, run_id="run_orig_done", project_id="proj_replay"),
    )
    orig_result = run_agent(
        cfg,
        inputs,
        orig_ctx,
        workspace=str(orig_ws),
        output_models={"RunResult": _FinishOutput},
        run_id="run_orig_done",
        project_id="proj_replay",
    )
    assert orig_result.status == "done"

    replayed = replay_run(
        orig_log,
        cfg,
        inputs,
        tools=_build_dispatcher(),
        policy=_AllowAllPolicy(),
        workspace=str(replay_ws),
        memory=FakeMemoryStore(),
        output_models={"RunResult": _FinishOutput},
        replay_log_path=replay_log,
    )

    assert replayed.states_match is True
    assert replayed.original_state.state == RunState.COMPLETED
    assert replayed.replay_state.state == RunState.COMPLETED
    assert replayed.replay_state.step == replayed.original_state.step
    assert replayed.replay_state.input_tokens == 120
    assert replayed.replay_state.output_tokens == 45
    assert replayed.run_result.status == "done"
    assert replayed.replies_replayed == 3
    assert (replay_ws / "hello.py").read_text(encoding="utf-8") == (
        orig_ws / "hello.py"
    ).read_text(encoding="utf-8")


def test_replay_limit_suspended_run_reproduces_final_state(tmp_path: Path) -> None:
    orig_ws = tmp_path / "orig_ws"
    replay_ws = tmp_path / "replay_ws"
    orig_ws.mkdir()
    replay_ws.mkdir()
    (orig_ws / "note.txt").write_text("alpha\n", encoding="utf-8")
    (replay_ws / "note.txt").write_text("alpha\n", encoding="utf-8")

    orig_log = tmp_path / "orig_limit_events.jsonl"
    replies = [
        ModelReply(
            text="Reading note.txt.",
            tool_calls=[ToolCall(id="tc1", name="read", args={"path": "note.txt"})],
            usage=Usage(input_tokens=20, output_tokens=8, cost_usd=0.001),
            stop_reason="tool_calls",
        ),
        ModelReply(
            text="Reading again.",
            tool_calls=[ToolCall(id="tc2", name="read", args={"path": "note.txt"})],
            usage=Usage(input_tokens=25, output_tokens=9, cost_usd=0.001),
            stop_reason="tool_calls",
        ),
    ]

    cfg = _build_config(max_steps=2)
    inputs = _TaskInput()
    orig_ctx = RunContext(
        model=FakeModelAdapter(replies),
        tools=_build_dispatcher(),
        policy=_AllowAllPolicy(),
        memory=FakeMemoryStore(),
        events=JsonlEventLogger(orig_log, run_id="run_orig_limit", project_id="proj_replay"),
    )
    orig_result = run_agent(
        cfg,
        inputs,
        orig_ctx,
        workspace=str(orig_ws),
        output_models={"RunResult": _FinishOutput},
        run_id="run_orig_limit",
        project_id="proj_replay",
    )
    assert orig_result.status == "blocked"

    replayed = replay_run(
        orig_log,
        cfg,
        inputs,
        tools=_build_dispatcher(),
        policy=_AllowAllPolicy(),
        workspace=str(replay_ws),
        memory=FakeMemoryStore(),
        output_models={"RunResult": _FinishOutput},
    )

    assert replayed.states_match is True
    assert replayed.original_state.state == RunState.SUSPENDED
    assert replayed.replay_state.state == RunState.SUSPENDED
    assert replayed.run_result.status == "blocked"
    assert replayed.replies_replayed == 2
