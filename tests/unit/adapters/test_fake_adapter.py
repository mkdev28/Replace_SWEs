import pytest

from backend.harness.adapters.fake import FakeModelAdapter
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage


def _reply(text: str, *, tool_name: str | None = None) -> ModelReply:
    calls = (
        [ToolCall(id="c1", name=tool_name, args={"path": "a.py"})]
        if tool_name
        else []
    )
    return ModelReply(
        text=text,
        tool_calls=calls,
        usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.0001),
        stop_reason="tool_use" if calls else "stop",
    )


def test_fake_adapter_satisfies_protocol() -> None:
    adapter = FakeModelAdapter([_reply("hi")])
    assert isinstance(adapter, ModelAdapter)


def test_fake_adapter_returns_scripted_replies_and_records_calls() -> None:
    r1 = _reply("step 1", tool_name="read")
    r2 = _reply("done")
    adapter = FakeModelAdapter([r1, r2])

    msgs = [{"role": "user", "content": "fix bug"}]
    tools = [{"type": "function", "function": {"name": "read"}}]

    out1 = adapter.call(msgs, tools, model="cheap-coder", max_tokens=512, temperature=0.2)
    out2 = adapter.call(msgs, tools, model="cheap-coder", max_tokens=256)

    assert out1 == r1
    assert out2 == r2
    assert len(adapter.calls) == 2
    assert adapter.calls[0].model == "cheap-coder"
    assert adapter.calls[0].max_tokens == 512
    assert adapter.calls[0].temperature == 0.2
    assert adapter.calls[1].temperature == 0.0


def test_fake_adapter_supports_exception_and_callable_entries() -> None:
    adapter = FakeModelAdapter([
        RuntimeError("transient"),
        lambda msgs, tools, model, max_tokens, temperature: _reply(f"saw {len(msgs)}"),
    ])

    with pytest.raises(RuntimeError, match="transient"):
        adapter.call([], [], model="m", max_tokens=10)

    out = adapter.call([{"role": "user", "content": "x"}], [], model="m", max_tokens=10)
    assert out.text == "saw 1"


def test_fake_adapter_raises_when_exhausted() -> None:
    adapter = FakeModelAdapter([])
    with pytest.raises(RuntimeError, match="no more scripted replies"):
        adapter.call([], [], model="m", max_tokens=10)
