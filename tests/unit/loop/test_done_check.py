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
            ),
            ModelReply(
                text="Attempt 2 summary",
                tool_calls=[],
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
            ModelReply(text="All done", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5)),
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
