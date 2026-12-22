from pathlib import Path

from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage
from backend.schemas.run import RunAgentFn, RunResult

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


def _fake_run_agent(config: object, inputs: dict, ctx: object) -> RunResult:
    return RunResult(
        run_id="run_fake",
        status="completed",
        output={"ok": True},
        usage=Usage(input_tokens=10, output_tokens=5),
        steps=1,
    )


def test_run_result_example_validates() -> None:
    raw = (EXAMPLES_DIR / "run_result.json").read_text(encoding="utf-8")
    obj = RunResult.model_validate_json(raw)
    assert obj.run_id == "run_001"
    assert obj.status == "completed"
    assert obj.steps == 4
    assert obj.usage.input_tokens == 4200


def test_run_agent_protocol() -> None:
    assert isinstance(_fake_run_agent, RunAgentFn)
    result = _fake_run_agent({}, {"task": "fix"}, {})
    assert result.status == "completed"
