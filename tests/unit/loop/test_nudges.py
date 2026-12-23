from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.loop.runner import NUDGE_MESSAGE, run_agent
from backend.schemas.config import Limits
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext
from tests.unit.loop.fakes import FakePolicy, FakeTool, TaskInput, make_config


def test_empty_tool_call_injects_nudge_and_recovers() -> None:
    model = FakeModelAdapter(
        [
            ModelReply(text="Thinking...", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5)),
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(model=model, tools={"finish": FakeTool("finish")}, policy=FakePolicy())
    result = run_agent(make_config(), TaskInput(), ctx)

    assert result.status == "done"
    assert any(m.get("content") == NUDGE_MESSAGE for m in model.calls[1].messages)


def test_more_than_two_nudges_counts_as_failed_and_blocks_on_repeat() -> None:
    no_tool = ModelReply(text="Just talking", tool_calls=[], usage=Usage(input_tokens=5, output_tokens=5))
    model = FakeModelAdapter([no_tool, no_tool, no_tool, no_tool])
    ctx = RunContext(model=model, tools={"finish": FakeTool("finish")}, policy=FakePolicy())
    result = run_agent(make_config(limits=Limits(max_steps=10)), TaskInput(), ctx)

    assert result.status == "blocked"
    assert "repeated_error" in result.reason
    assert len(model.calls) == 4
