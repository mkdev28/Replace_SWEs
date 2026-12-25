from pathlib import Path

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.runner import RunContext, run_agent
from backend.harness.memory.fake import FakeMemoryStore
from backend.harness.state import rebuild_run_state
from backend.harness.tools import Dispatcher, ToolRegistry
from backend.harness.tools.finish import FinishTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunResult
from backend.schemas.sandbox import ExecResult
from backend.schemas.state import RunState
from backend.schemas.tool import ToolResult


class _TaskInput(BaseModel):
    task: str = "demo"


class _FinishPayload(BaseModel):
    summary: str


class _EchoTool:
    name = "read"
    description = "Read stub"
    input_model = _TaskInput

    def run(self, args: BaseModel, workspace: str) -> object:
        from backend.schemas.tool import ToolResult

        return ToolResult(ok=True, output="hello")


class _AskThenAllowPolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        if call.name == "read":
            return Decision(action="ask", reason="needs review")
        return Decision(action="allow")


class _FakeApprovals:
    def request(self, call: ToolCall) -> ToolResult:
        return ToolResult(ok=True, output="Approved.")


class _FakeSandbox:
    def start(self, workspace: str, image: str) -> None:
        pass

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        return ExecResult(exit_code=0, stdout="", stderr="")

    def stop(self) -> None:
        pass


def test_run_agent_emits_full_model_reply_and_rebuilds_state(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_m20", project_id="proj_m20")

    replies = [
        ModelReply(
            text="Let me read first.",
            tool_calls=[ToolCall(id="tc1", name="read", args={"task": "x"})],
            usage=Usage(input_tokens=40, output_tokens=15, cost_usd=0.002),
            stop_reason="tool_use",
        ),
        ModelReply(
            text="All done.",
            tool_calls=[ToolCall(id="tc2", name="finish", args={"summary": "ok"})],
            usage=Usage(input_tokens=30, output_tokens=10, cost_usd=0.001),
            stop_reason="tool_use",
        ),
    ]

    reg = ToolRegistry()
    reg.register(_EchoTool())  # type: ignore[arg-type]
    reg.register(FinishTool(_FinishPayload))  # type: ignore[arg-type]

    cfg = AgentConfig(
        name="developer",
        model="fake",
        prompt="Be helpful.",
        tools=["read", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=5, token_cap=10_000, wall_seconds=60),
        checks=[],
        output_model="RunResult",
    )
    ctx = RunContext(
        model=FakeModelAdapter(replies),
        tools=Dispatcher(reg),
        policy=_AskThenAllowPolicy(),
        sandbox=_FakeSandbox(),
        memory=FakeMemoryStore(),
        events=logger,
        approvals=_FakeApprovals(),
    )

    result = run_agent(
        cfg,
        _TaskInput(),
        ctx,
        workspace=str(tmp_path),
        output_models={"RunResult": _FinishPayload},
        run_id="run_m20",
        project_id="proj_m20",
    )
    assert isinstance(result, RunResult)
    assert result.status == "done"

    events = read_events(log_path)
    kinds = [ev.kind for ev in events]
    assert EventKind.SESSION_STARTED in kinds
    assert EventKind.MODEL_CALL in kinds
    assert EventKind.TOOL_CALL in kinds
    assert EventKind.PERMISSION_ASKED in kinds
    assert EventKind.PERMISSION_DECIDED in kinds
    assert EventKind.TOOL_RESULT in kinds
    assert EventKind.CHECKPOINT in kinds
    assert EventKind.DONE in kinds

    # Known-gap #10: full ModelReply is stored and round-trips cleanly
    model_events = [ev for ev in events if ev.kind == EventKind.MODEL_CALL]
    assert len(model_events) == 2
    reconstructed = ModelReply.model_validate(model_events[0].data["reply"])
    assert reconstructed == replies[0]

    # State rebuilds from the log
    rebuilt = rebuild_run_state(events)
    assert rebuilt.run_id == "run_m20"
    assert rebuilt.state == RunState.COMPLETED
    assert rebuilt.input_tokens == 70
    assert rebuilt.output_tokens == 25
