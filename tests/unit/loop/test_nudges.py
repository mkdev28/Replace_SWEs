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


def test_no_progress_warning_ignores_one_repeat_and_warns_at_threshold() -> None:
    edit_tool = FakeTool("edit", ok=True, output="edited a.py")
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"value": "same"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="edit", args={"value": "same"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c3", name="edit", args={"value": "same"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c4", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"edit": edit_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["edit", "finish"]),
        TaskInput(),
        ctx,
        no_progress_threshold=2,
    )

    assert result.status == "done"
    assert not any("No progress detected" in str(m.get("content", "")) for m in model.calls[2].messages)
    assert any("No progress detected" in str(m.get("content", "")) for m in model.calls[3].messages)


def test_no_progress_warning_covers_repeated_test_failures() -> None:
    run_tool = FakeTool("run", ok=False, output="1 failed")
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="run", args={"value": "pytest"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="run", args={"value": "pytest"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"run": run_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["run", "finish"]),
        TaskInput(),
        ctx,
        no_progress_threshold=2,
    )
    assert result.status == "blocked"
    assert "repeated_error" in result.reason


def test_legitimate_multi_range_reads_do_not_trigger_no_progress() -> None:
    read_tool = FakeTool("read", ok=True, output="chunk")
    edit_tool = FakeTool("edit", ok=True, output="updated")
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="r1", name="read", args={"path": "config.py", "line_start": 1, "line_end": 100})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="r2", name="read", args={"path": "config.py", "line_start": 101, "line_end": 200})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="r3", name="read", args={"path": "config.py", "line_start": 201, "line_end": 300})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="e1", name="edit", args={"path": "config.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="f1", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"read": read_tool, "edit": edit_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["read", "edit", "finish"]),
        TaskInput(),
        ctx,
        no_progress_threshold=2,
    )
    assert result.status == "done"
    assert not any(
        "No progress detected" in str(m.get("content", ""))
        for call in model.calls
        for m in call.messages
    )


def test_read_edit_reread_invalidates_read_signature() -> None:
    read_tool = FakeTool("read", ok=True, output="same text")
    edit_tool = FakeTool("edit", ok=True, output="updated")
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="r1", name="read", args={"path": "a.py", "line_start": 1, "line_end": 200})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="r2", name="read", args={"path": "a.py", "line_start": 1, "line_end": 200})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="e1", name="edit", args={"path": "a.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="r3", name="read", args={"path": "a.py", "line_start": 1, "line_end": 200})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="r4", name="read", args={"path": "a.py", "line_start": 1, "line_end": 200})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="f1", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"read": read_tool, "edit": edit_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["read", "edit", "finish"]),
        TaskInput(),
        ctx,
        no_progress_threshold=2,
    )
    assert result.status == "done"
    assert not any(
        "No progress detected" in str(m.get("content", ""))
        for call in model.calls
        for m in call.messages
    )


def test_changing_test_results_reset_no_progress() -> None:
    from backend.schemas.tool import ToolResult

    outputs = iter(
        [
            ToolResult(ok=False, output="2 failed"),
            ToolResult(ok=False, output="1 failed"),
            ToolResult(ok=True, output="1 passed"),
        ]
    )

    class _SeqRunTool(FakeTool):
        def __init__(self) -> None:
            super().__init__("run")

        def run(self, args: object, workspace: str = ".") -> ToolResult:
            return next(outputs)

    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="t1", name="run", args={"cmd": ["pytest"]})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="t2", name="run", args={"cmd": ["pytest"]})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="t3", name="run", args={"cmd": ["pytest"]})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="f1", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"run": _SeqRunTool(), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["run", "finish"]),
        TaskInput(),
        ctx,
        no_progress_threshold=2,
    )
    assert result.status == "done"


def test_alternating_repeated_reads_stop_at_five_consecutive_no_progress() -> None:
    read_tool = FakeTool("read", ok=True, output="unchanged content")
    seq = [
        ("a1", "a.py"),
        ("b1", "b.py"),
        ("a2", "a.py"),  # repeat 1 (cnp=1)
        ("b2", "b.py"),  # repeat 2 (cnp=2)
        ("a3", "a.py"),  # repeat 3 (cnp=3, nudge)
        ("b3", "b.py"),  # repeat 4 (cnp=4, nudge)
        ("a4", "a.py"),  # repeat 5 (cnp=5, hard stop)
    ]
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id=cid, name="read", args={"path": path, "line_start": 1, "line_end": 200})],
                usage=Usage(input_tokens=10, output_tokens=5),
            )
            for cid, path in seq
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"read": read_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["read", "finish"]),
        TaskInput(),
        ctx,
        no_progress_threshold=2,
    )
    assert result.status == "blocked"
    assert "no_progress limit reached" in result.reason


def test_read_line_end_variation_nudges_at_three_and_stops_at_five_no_progress() -> None:
    read_tool = FakeTool("read", ok=True, output="1: x = 1\n")
    line_ends = [400, 200, 300, 200, 400, 200]
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id=f"r{i}", name="read", args={"path": "ini.py", "line_start": 1, "line_end": end})],
                usage=Usage(input_tokens=10, output_tokens=5),
            )
            for i, end in enumerate(line_ends, start=1)
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"read": read_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["read", "finish"]),
        TaskInput(),
        ctx,
        no_progress_threshold=2,
    )
    assert result.status == "blocked"
    assert "no_progress limit reached" in result.reason
    # Nudge appears after call 3 (index 3) and not before call 3 (index 2).
    assert not any("No progress detected" in str(m.get("content", "")) for m in model.calls[2].messages)
    assert any("No progress detected" in str(m.get("content", "")) for m in model.calls[3].messages)


def test_start_line_and_end_line_multi_range_vs_repeated_end_line() -> None:
    read_tool = FakeTool("read", ok=True, output="identical chunk")
    edit_tool = FakeTool("edit", ok=True, output="updated")

    # Distinct start_line (even with identical output) -> never triggers no_progress
    distinct_model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="r1", name="read", args={"path": "big.py", "start_line": 1, "end_line": 100})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="r2", name="read", args={"path": "big.py", "start_line": 101, "end_line": 200})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="r3", name="read", args={"path": "big.py", "start_line": 201, "end_line": 300})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="e1", name="edit", args={"path": "big.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="f1", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    res_ok = run_agent(
        make_config(tools=["read", "edit", "finish"]),
        TaskInput(),
        RunContext(
            model=distinct_model,
            tools={"read": read_tool, "edit": edit_tool, "finish": FakeTool("finish")},
            policy=FakePolicy(),
        ),
        no_progress_threshold=2,
    )
    assert res_ok.status == "done"

    # Repeated end_line tweaks on start_line=1 -> nudges at 3, stops at 5
    repeat_model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id=f"r{i}", name="read", args={"path": "s.py", "start_line": 1, "end_line": end})],
                usage=Usage(input_tokens=10, output_tokens=5),
            )
            for i, end in enumerate((400, 200, 200, 20, 20, 20), start=1)
        ]
    )
    res_stop = run_agent(
        make_config(tools=["read", "finish"]),
        TaskInput(),
        RunContext(
            model=repeat_model,
            tools={"read": read_tool, "finish": FakeTool("finish")},
            policy=FakePolicy(),
        ),
        no_progress_threshold=2,
    )
    assert res_stop.status == "blocked"
    assert "no_progress limit reached" in res_stop.reason


def test_policy_denied_and_failing_run_do_not_reset_no_progress() -> None:
    from backend.schemas.policy import Decision

    class _DenyBashPolicy(FakePolicy):
        def check(self, agent: str, call: ToolCall) -> Decision:
            if call.name == "run" and call.args.get("cmd") == ["bash", "-lc", "pytest"]:
                return Decision(action="deny", reason="bash -lc not allowed")
            return Decision(action="allow", reason="ok")

    read_tool = FakeTool("read", ok=True, output="1: x = 1\n")
    fail_run = FakeTool("run", ok=False, output="Exit code 1\n1 failed")
    model = FakeModelAdapter(
        [
            ModelReply(tool_calls=[ToolCall(id="r1", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),
            ModelReply(tool_calls=[ToolCall(id="r2", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=1
            ModelReply(tool_calls=[ToolCall(id="r3", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=2
            ModelReply(tool_calls=[ToolCall(id="d1", name="run", args={"cmd": ["bash", "-lc", "pytest"]})], usage=Usage(input_tokens=10, output_tokens=5)),  # denied: must NOT reset
            ModelReply(tool_calls=[ToolCall(id="f_run", name="run", args={"cmd": ["pytest"]})], usage=Usage(input_tokens=10, output_tokens=5)),  # failing run: must NOT reset
            ModelReply(tool_calls=[ToolCall(id="r4", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=3
            ModelReply(tool_calls=[ToolCall(id="r5", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=4
            ModelReply(tool_calls=[ToolCall(id="r6", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=5 -> stop
        ]
    )
    res = run_agent(
        make_config(tools=["read", "run", "finish"]),
        TaskInput(),
        RunContext(
            model=model,
            tools={"read": read_tool, "run": fail_run, "finish": FakeTool("finish")},
            policy=_DenyBashPolicy(),
        ),
        no_progress_threshold=2,
    )
    assert res.status == "blocked"
    assert "no_progress limit reached" in res.reason


def test_passing_run_resets_no_progress_counter() -> None:
    read_tool = FakeTool("read", ok=True, output="1: x = 1\n")
    pass_run = FakeTool("run", ok=True, output="1 passed")
    model = FakeModelAdapter(
        [
            ModelReply(tool_calls=[ToolCall(id="r1", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),
            ModelReply(tool_calls=[ToolCall(id="r2", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=1
            ModelReply(tool_calls=[ToolCall(id="r3", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=2
            ModelReply(tool_calls=[ToolCall(id="r4", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=3
            ModelReply(tool_calls=[ToolCall(id="p1", name="run", args={"cmd": ["pytest"]})], usage=Usage(input_tokens=10, output_tokens=5)),  # ok=True -> resets cnp=0
            ModelReply(tool_calls=[ToolCall(id="r5", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=1
            ModelReply(tool_calls=[ToolCall(id="r6", name="read", args={"path": "a.py", "start_line": 1, "end_line": 200})], usage=Usage(input_tokens=10, output_tokens=5)),  # cnp=2 (not 5!)
            ModelReply(tool_calls=[ToolCall(id="fin", name="finish", args={"value": "done"})], usage=Usage(input_tokens=10, output_tokens=5)),
        ]
    )
    res = run_agent(
        make_config(tools=["read", "run", "finish"]),
        TaskInput(),
        RunContext(
            model=model,
            tools={"read": read_tool, "run": pass_run, "finish": FakeTool("finish")},
            policy=FakePolicy(),
        ),
        no_progress_threshold=2,
    )
    assert res.status == "done"
