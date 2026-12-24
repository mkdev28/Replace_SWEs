from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.loop.runner import NUDGE_MESSAGE, run_agent
from backend.schemas.config import Limits
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext
from backend.schemas.sandbox import CheckResult, Sandbox
from backend.schemas.tool import ToolResult
from tests.unit.loop.fakes import FakePolicy, FakeTool, TaskInput, make_config


class _StrictFinishOutput(BaseModel):
    summary: str


class _StrictFinishTool:
    name = "finish"
    description = "Finish with summary"
    input_model = _StrictFinishOutput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, _StrictFinishOutput)
        return ToolResult(ok=True, output=args.summary)


def test_denied_finish_never_completes_or_runs_checks() -> None:
    checks_called = False

    def check_runner(checks: list[str], sandbox: Sandbox | None) -> list[CheckResult]:
        nonlocal checks_called
        checks_called = True
        return [CheckResult(name="pytest", passed=True, output="ok")]

    finish_call = ToolCall(id="c1", name="finish", args={"value": "done"})
    model = FakeModelAdapter(
        [
            ModelReply(tool_calls=[finish_call], usage=Usage(input_tokens=10, output_tokens=5)),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"finish": FakeTool("finish")},
        policy=FakePolicy({"finish": Decision(action="deny", reason="Tests not run")}),
    )
    result = run_agent(
        make_config(limits=Limits(failed_finishes=1), checks=["pytest"]),
        TaskInput(),
        ctx,
        check_runner=check_runner,
    )

    assert result.status == "blocked"
    assert checks_called is False


def test_rejected_ask_on_finish_never_completes() -> None:
    finish_call = ToolCall(id="c1", name="finish", args={"value": "done"})
    model = FakeModelAdapter(
        [
            ModelReply(tool_calls=[finish_call], usage=Usage(input_tokens=10, output_tokens=5)),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"finish": FakeTool("finish")},
        policy=FakePolicy({"finish": Decision(action="ask", reason="Confirm")}),
        approvals=lambda call: ToolResult(ok=False, output="Human rejected finish"),
    )
    result = run_agent(make_config(limits=Limits(failed_finishes=1)), TaskInput(), ctx)
    assert result.status == "blocked"


def test_failed_checks_increment_failed_finishes_then_recover_with_evidence() -> None:
    outcomes = [
        [CheckResult(name="pytest", passed=False, output="1 failed"), CheckResult(name="ruff", passed=True, output="ok")],
        [CheckResult(name="pytest", passed=True, output="5 passed"), CheckResult(name="ruff", passed=True, output="ok")],
    ]

    def check_runner(checks: list[str], sandbox: Sandbox | None) -> list[CheckResult]:
        return outcomes.pop(0)

    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="finish", args={"summary": "attempt 1"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"summary": "fixed all"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"finish": _StrictFinishTool()},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(limits=Limits(failed_finishes=3), checks=["pytest", "ruff"]),
        TaskInput(),
        ctx,
        check_runner=check_runner,
        output_models={"TaskOutput": _StrictFinishOutput},
    )

    assert result.status == "done"
    assert "fixed all" in result.summary
    assert "pytest=pass" in result.summary
    assert "ruff=pass" in result.summary


def test_invalid_output_schema_never_completes() -> None:
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="finish", args={"wrong": 1})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(limits=Limits(failed_finishes=1)),
        TaskInput(),
        ctx,
        output_models={"TaskOutput": _StrictFinishOutput},
    )
    assert result.status == "blocked"


def test_plain_text_after_file_change_runs_checks_and_finishes() -> None:
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                text="Fixed the bug and all tests pass.",
                tool_calls=[],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="stop",
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"]),
        TaskInput(),
        ctx,
        check_runner=lambda cmds, sb: [CheckResult(name="pytest", passed=True, output="1 passed")],
    )

    assert result.status == "done"
    assert result.summary.startswith("Fixed the bug and all tests pass.")
    assert "pytest=pass" in result.summary
    assert result.changed_files == ["src/app.py"]


def test_plain_text_after_file_change_sends_check_failure_and_counts_failed_finish() -> None:
    outcomes = [
        [CheckResult(name="pytest", passed=False, output="1 failed")],
        [CheckResult(name="pytest", passed=True, output="1 passed")],
    ]
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                text="Attempt 1 summary",
                tool_calls=[],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="stop",
            ),
            ModelReply(
                text="Attempt 2 summary",
                tool_calls=[],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="stop",
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"], limits=Limits(failed_finishes=2)),
        TaskInput(),
        ctx,
        check_runner=lambda cmds, sb: outcomes.pop(0),
    )

    assert result.status == "done"
    assert "Attempt 2 summary" in result.summary
    assert any(
        "finish checks failed: pytest: 1 failed" in str(m.get("content", ""))
        for m in model.calls[2].messages
    )

    model2 = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                text="Still broken",
                tool_calls=[],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="stop",
            ),
        ]
    )
    ctx2 = RunContext(
        model=model2,
        tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    blocked = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"], limits=Limits(failed_finishes=1)),
        TaskInput(),
        ctx2,
        check_runner=lambda cmds, sb: [CheckResult(name="pytest", passed=False, output="1 failed")],
    )
    assert blocked.status == "blocked"
    assert "failed_finishes" in blocked.reason


def test_plain_text_without_file_changes_nudges() -> None:
    check_call_count = 0

    def check_runner(cmds: list[str], sb: Sandbox | None) -> list[CheckResult]:
        nonlocal check_call_count
        check_call_count += 1
        return [CheckResult(name="pytest", passed=True, output="ok")]

    model = FakeModelAdapter(
        [
            ModelReply(text="Thinking out loud", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5)),
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(model=model, tools={"finish": FakeTool("finish")}, policy=FakePolicy())
    result = run_agent(
        make_config(checks=["pytest"]),
        TaskInput(),
        ctx,
        check_runner=check_runner,
    )

    assert result.status == "done"
    assert check_call_count == 1
    assert any(m.get("content") == NUDGE_MESSAGE for m in model.calls[1].messages)


def test_plain_text_without_checks_configured_nudges() -> None:
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(text="Done", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5)),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(make_config(tools=["edit", "finish"], checks=[]), TaskInput(), ctx)

    assert result.status == "done"
    assert any(m.get("content") == NUDGE_MESSAGE for m in model.calls[2].messages)


def test_empty_plain_text_after_file_change_nudges() -> None:
    check_call_count = 0

    def check_runner(cmds: list[str], sb: Sandbox | None) -> list[CheckResult]:
        nonlocal check_call_count
        check_call_count += 1
        return [CheckResult(name="pytest", passed=True, output="ok")]

    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(text="   ", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5)),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"]),
        TaskInput(),
        ctx,
        check_runner=check_runner,
    )

    assert result.status == "done"
    assert check_call_count == 1
    assert any(m.get("content") == NUDGE_MESSAGE for m in model.calls[2].messages)


def test_plain_text_finish_respects_finish_policy_deny() -> None:
    checks_called = False

    def check_runner(cmds: list[str], sb: Sandbox | None) -> list[CheckResult]:
        nonlocal checks_called
        checks_called = True
        return [CheckResult(name="pytest", passed=True, output="ok")]

    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                text="All done",
                tool_calls=[],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="stop",
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
        policy=FakePolicy({"finish": Decision(action="deny", reason="Tests not approved")}),
    )
    result = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"], limits=Limits(failed_finishes=1)),
        TaskInput(),
        ctx,
        check_runner=check_runner,
    )

    assert result.status == "blocked"
    assert "failed_finishes" in result.reason
    assert checks_called is False


def test_plain_text_with_non_stop_reason_does_not_complete() -> None:
    check_calls = 0

    def check_runner(cmds: list[str], sb: Sandbox | None) -> list[CheckResult]:
        nonlocal check_calls
        check_calls += 1
        return [CheckResult(name="pytest", passed=True, output="ok")]

    for reason in ("", "length", "tool_calls"):
        check_calls = 0
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    stop_reason="tool_calls",
                ),
                ModelReply(
                    text="Done fixing.",
                    tool_calls=[],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    stop_reason=reason,
                ),
                ModelReply(
                    tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    stop_reason="tool_calls",
                ),
            ]
        )
        ctx = RunContext(
            model=model,
            tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
            policy=FakePolicy(),
        )
        result = run_agent(
            make_config(tools=["edit", "finish"], checks=["pytest"]),
            TaskInput(),
            ctx,
            check_runner=check_runner,
        )
        assert result.status == "done"
        assert check_calls == 1
        assert any(m.get("content") == NUDGE_MESSAGE for m in model.calls[2].messages)


def test_rejected_provider_reply_never_completes_or_enters_history() -> None:
    events: list[tuple[str, dict]] = []
    check_calls = 0

    def check_runner(cmds: list[str], sb: Sandbox | None) -> list[CheckResult]:
        nonlocal check_calls
        check_calls += 1
        return [CheckResult(name="pytest", passed=True, output="ok")]

    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                text='[rejected:tool_use_failed] failed_generation={"name": "json"}',
                tool_calls=[],
                usage=Usage(input_tokens=0, output_tokens=0),
                stop_reason="tool_use_failed",
            ),
            ModelReply(
                text='[rejected:tool_use_failed] failed_generation={"name": "json"}',
                tool_calls=[],
                usage=Usage(input_tokens=0, output_tokens=0),
                stop_reason="tool_use_failed",
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
        events=lambda kind, data: events.append((kind, data)),
    )
    result = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"], limits=Limits(max_steps=10)),
        TaskInput(),
        ctx,
        check_runner=check_runner,
    )

    assert result.status == "blocked"
    assert "repeated_error" in result.reason
    assert result.summary == ""
    assert check_calls == 0
    assert not any(kind == "done" for kind, _ in events)
    assert any(kind == "error" and data.get("stage") == "provider_rejection" for kind, data in events)
    for call in model.calls:
        for msg in call.messages:
            assert "[rejected:" not in str(msg.get("content", ""))


def test_completed_by_events_distinguish_finish_and_text_fallback() -> None:
    events_finish: list[tuple[str, dict]] = []
    model_finish = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    res_finish = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"]),
        TaskInput(),
        RunContext(
            model=model_finish,
            tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
            policy=FakePolicy(),
            events=lambda k, d: events_finish.append((k, d)),
        ),
        check_runner=lambda cmds, sb: [CheckResult(name="pytest", passed=True, output="ok")],
    )
    assert res_finish.status == "done"
    assert any(k == "checkpoint" and d.get("completed_by") == "finish" for k, d in events_finish)

    events_fallback: list[tuple[str, dict]] = []
    model_fallback = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="edit", args={"path": "src/app.py"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                text="All tests pass now.",
                tool_calls=[],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="stop",
            ),
        ]
    )
    res_fallback = run_agent(
        make_config(tools=["edit", "finish"], checks=["pytest"]),
        TaskInput(),
        RunContext(
            model=model_fallback,
            tools={"edit": FakeTool("edit"), "finish": FakeTool("finish")},
            policy=FakePolicy(),
            events=lambda k, d: events_fallback.append((k, d)),
        ),
        check_runner=lambda cmds, sb: [CheckResult(name="pytest", passed=True, output="ok")],
    )
    assert res_fallback.status == "done"
    assert any(k == "checkpoint" and d.get("completed_by") == "text_fallback" for k, d in events_fallback)
