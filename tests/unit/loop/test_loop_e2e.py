from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.loop.runner import run_agent
from backend.schemas.config import Limits
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunAgentFn, RunContext
from tests.unit.loop.fakes import (
    FakePolicy,
    FakeSandbox,
    FakeTool,
    TaskInput,
    make_config,
)


def test_run_agent_satisfies_protocol_and_completes_multistep_run() -> None:
    assert isinstance(run_agent, RunAgentFn)
    fake_tool = FakeTool("fake_tool", output="read ok")
    finish_tool = FakeTool("finish", output="all done")
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="fake_tool", args={"value": "x"})],
                usage=Usage(input_tokens=20, output_tokens=10),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=25, output_tokens=15),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"fake_tool": fake_tool, "finish": finish_tool},
        policy=FakePolicy(),
        sandbox=FakeSandbox(),
    )
    result = run_agent(make_config(), TaskInput(task_id="t99"), ctx, workspace="/tmp/ws")

    assert result.status == "done"
    assert result.task_id == "t99"
    assert result.tokens_used == 70
    assert len(fake_tool.invocations) == 1
    assert fake_tool.invocations[0][1] == "/tmp/ws"


def test_run_agent_blocks_when_token_cap_too_small_for_next_call() -> None:
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="fake_tool", args={"value": "1"})],
                usage=Usage(input_tokens=50, output_tokens=40),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=5, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"fake_tool": FakeTool("fake_tool"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(limits=Limits(token_cap=100)),
        TaskInput(),
        ctx,
        max_tokens=4096,
        min_call_tokens=16,
    )

    assert result.status == "blocked"
    assert "too small" in result.reason
    assert len(model.calls) == 1
    assert model.calls[0].max_tokens == 100


def test_run_agent_works_with_and_without_memory_and_does_not_mutate_it() -> None:
    from backend.harness.memory.fake import FakeMemoryStore
    from backend.schemas.memory import MemoryItem

    store = FakeMemoryStore()
    store.add("proj_1", MemoryItem(text="existing fact", source_run_id="r0"))

    for mem in (None, store):
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="finish", args={"value": "done"})],
                    usage=Usage(input_tokens=10, output_tokens=5),
                ),
            ]
        )
        ctx = RunContext(
            model=model,
            tools={"finish": FakeTool("finish")},
            policy=FakePolicy(),
            memory=mem,
        )
        res = run_agent(make_config(), TaskInput(), ctx)
        assert res.status == "done"

    assert store.search("proj_1", "") == [MemoryItem(text="existing fact", source_run_id="r0")]


def test_duplicate_call_id_is_never_executed_twice() -> None:
    fake_tool = FakeTool("fake_tool", output="ran")
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="dup_1", name="fake_tool", args={"value": "1"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="dup_1", name="fake_tool", args={"value": "1"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"fake_tool": fake_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(make_config(), TaskInput(), ctx)

    assert result.status == "done"
    assert len(fake_tool.invocations) == 1
    assert any("Duplicate tool call id 'dup_1'" in str(m.get("content", "")) for m in model.calls[2].messages)


def test_fatal_model_error_returns_failed() -> None:
    model = FakeModelAdapter([RuntimeError("provider crashed")])
    ctx = RunContext(
        model=model,
        tools={"finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(make_config(), TaskInput(), ctx)

    assert result.status == "failed"
    assert "provider crashed" in result.reason


def test_fatal_tool_error_returns_failed_while_correctable_error_continues() -> None:
    crashing_tool = FakeTool("crash_tool", error=OSError("disk dead"))
    model_crash = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="crash_tool", args={"value": "x"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx_crash = RunContext(
        model=model_crash,
        tools={"crash_tool": crashing_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    res_crash = run_agent(make_config(tools=["crash_tool", "finish"]), TaskInput(), ctx_crash)
    assert res_crash.status == "failed"
    assert "disk dead" in res_crash.reason

    model_bad_args = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="fake_tool", args={"value": 12345})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx_ok = RunContext(
        model=model_bad_args,
        tools={"fake_tool": FakeTool("fake_tool"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    res_ok = run_agent(make_config(), TaskInput(), ctx_ok)
    assert res_ok.status == "done"
    assert any("Invalid arguments" in str(m.get("content", "")) for m in model_bad_args.calls[1].messages)


def test_tool_result_log_stores_full_5000_chars_and_caps_over_100k() -> None:
    five_k = "A" * 2500 + "MIDDLE" + "B" * 2494
    assert len(five_k) == 5000
    huge = "X" * 100_500
    events: list[tuple[str, dict]] = []

    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="tool_5k", args={"value": "1"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="tool_huge", args={"value": "2"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c3", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={
            "tool_5k": FakeTool("tool_5k", output=five_k),
            "tool_huge": FakeTool("tool_huge", output=huge),
            "finish": FakeTool("finish"),
        },
        policy=FakePolicy(),
        events=lambda k, d: events.append((k, d)),
    )
    res = run_agent(
        make_config(tools=["tool_5k", "tool_huge", "finish"]),
        TaskInput(),
        ctx,
    )
    assert res.status == "done"

    tool_events = [d for k, d in events if k == "tool_result"]
    assert tool_events[0]["call"] == "tool_5k"
    assert tool_events[0]["output"] == five_k
    assert "output_truncated" not in tool_events[0]

    assert tool_events[1]["call"] == "tool_huge"
    assert tool_events[1]["output_truncated"] is True
    assert tool_events[1]["output_length"] == 100_500
    assert "[truncated 500 chars]" in tool_events[1]["output"]
