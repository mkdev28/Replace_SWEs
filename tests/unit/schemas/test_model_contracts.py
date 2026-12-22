from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from backend.schemas.config import AgentConfig
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunAgentFn, RunContext, RunResult

EXAMPLES_DIR = Path(__file__).parent


class _FakeAdapter:
    def call(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        return ModelReply(
            text="ok",
            usage=Usage(input_tokens=1, output_tokens=1),
        )


class _FakePolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


class _FakeInput(BaseModel):
    task: str


def test_tool_call_example_validates() -> None:
    raw = (EXAMPLES_DIR / "tool_call.json").read_text(encoding="utf-8")
    obj = ToolCall.model_validate_json(raw)
    assert obj.id == "call_001"
    assert obj.name == "read"
    assert obj.args["path"] == "src/app.py"


def test_usage_example_validates() -> None:
    raw = (EXAMPLES_DIR / "usage.json").read_text(encoding="utf-8")
    obj = Usage.model_validate_json(raw)
    assert obj.input_tokens == 1200
    assert obj.output_tokens == 350
    assert obj.cost_usd == 0.0024


def test_model_reply_example_validates() -> None:
    raw = (EXAMPLES_DIR / "model_reply.json").read_text(encoding="utf-8")
    obj = ModelReply.model_validate_json(raw)
    assert len(obj.tool_calls) == 1
    assert obj.tool_calls[0].name == "read"
    assert obj.stop_reason == "tool_use"


def test_model_adapter_protocol() -> None:
    adapter = _FakeAdapter()
    assert isinstance(adapter, ModelAdapter)
    reply = adapter.call([], [], model="fake", max_tokens=100)
    assert reply.text == "ok"


def _fake_run_agent(config: AgentConfig, inputs: BaseModel, ctx: RunContext) -> RunResult:
    return RunResult(
        task_id="task_fake",
        status="done",
        changed_files=["src/app.py"],
        summary="done",
        tokens_used=15,
        run_id="run_fake",
    )


def test_run_result_example_validates() -> None:
    raw = (EXAMPLES_DIR / "run_result.json").read_text(encoding="utf-8")
    obj = RunResult.model_validate_json(raw)
    assert obj.task_id == "task_001"
    assert obj.status == "done"
    assert obj.branch == "mod/task-001"
    assert obj.commit == "abc1234"
    assert obj.changed_files == ["src/pagination.py"]
    assert obj.summary == "Fixed off-by-one pagination slice"
    assert obj.tokens_used == 5180
    assert obj.run_id == "run_001"
    assert obj.reason == ""


def test_run_result_defaults_and_status_validation() -> None:
    blocked = RunResult(task_id="t1", status="blocked", run_id="r1", reason="token_cap")
    assert blocked.branch == ""
    assert blocked.commit is None
    assert blocked.changed_files == []
    assert blocked.summary == ""
    assert blocked.tokens_used == 0

    with pytest.raises(ValidationError):
        RunResult.model_validate({"task_id": "t1", "status": "completed", "run_id": "r1"})


def test_run_agent_protocol_and_context() -> None:
    assert isinstance(_fake_run_agent, RunAgentFn)
    ctx = RunContext(model=_FakeAdapter(), tools={}, policy=_FakePolicy())
    assert ctx.sandbox is None
    assert ctx.events is None
    assert ctx.approvals is None
    cfg = AgentConfig(
        name="developer",
        model="cheap-coder",
        prompt="prompts/developer.md",
        tools=["read"],
        permissions="policies/developer.yaml",
        output_model="RunResult",
    )
    result = _fake_run_agent(cfg, _FakeInput(task="fix"), ctx)
    assert result.status == "done"
    assert result.commit is None
