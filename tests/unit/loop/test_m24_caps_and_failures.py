from pathlib import Path
from typing import Any

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.approvals import ApprovalManager, ApprovalRecord
from backend.harness.loop.runner import run_agent
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.read import ReadTool
from backend.harness.tools.registry import ToolRegistry
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext
from tests.unit.loop.fakes import FakePolicy, TaskInput, make_config


def test_approved_ask_tool_actually_executes_tool(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("secret_payload_123\n", encoding="utf-8")

    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())

    class _AskReadPolicy(FakePolicy):
        def check(self, agent: str, call: ToolCall) -> Decision:
            if call.name == "read":
                return Decision(action="ask", reason="confirm read")
            return Decision(action="allow")

    def _approve(req: Any) -> ApprovalRecord:
        return ApprovalRecord(
            request_id=req.request_id,
            tool=req.tool,
            decision="approve",
            decided_by="human",
            decided_at="2026-12-29T00:00:00+00:00",
        )

    approvals = ApprovalManager(
        audit_path=tmp_path / "audit.jsonl",
        workspace_root=ws,
        responder=_approve,
    )
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read", args={"path": "hello.txt"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="finish",
                        args={
                            "run_id": "r1",
                            "task_id": "t1",
                            "status": "done",
                            "summary": "read approved",
                        },
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    res = run_agent(
        make_config(tools=["read", "finish"]),
        TaskInput(),
        RunContext(
            model=fake,
            tools=reg,
            policy=_AskReadPolicy(),
            approvals=approvals,
        ),
        workspace=str(ws),
    )
    assert res.status == "done"
    # Second model call must see the real ReadTool file contents, not just "Approved by..."
    tool_msgs = [m for m in fake.calls[1].messages if m.get("role") == "tool"]
    assert any("secret_payload_123" in str(m.get("content", "")) for m in tool_msgs), tool_msgs


def test_limits_cost_cap_and_80_percent_budget_warning() -> None:
    from backend.harness.loop.limits import check_budget_warning, check_limits
    from backend.harness.loop.state import LoopState
    from backend.schemas.config import Limits

    default_limits = Limits()
    assert default_limits.cost_cap_usd is None

    limits = Limits(max_steps=10, token_cap=100, cost_cap_usd=0.01)
    state = LoopState(run_id="r1", task_id="t1", started_at=100.0)

    # Below 80%: no warning, no limit
    state.record_usage(Usage(input_tokens=50, output_tokens=20, cost_usd=0.005))
    assert check_budget_warning(state, limits) is None
    assert check_limits(state, limits, now=101.0) is None

    # Reach 80% cost_cap_usd (0.008 >= 0.008) -> budget_warning once
    state.record_usage(Usage(input_tokens=5, output_tokens=0, cost_usd=0.003))
    warn = check_budget_warning(state, limits)
    assert warn is not None
    assert warn["cost_cap_usd"] == 0.01
    state.budget_warned = True
    assert check_budget_warning(state, limits) is None

    # Exceed cost_cap_usd -> limit reached
    state.record_usage(Usage(input_tokens=5, output_tokens=0, cost_usd=0.002))
    reason = check_limits(state, limits, now=101.0)
    assert reason is not None
    assert "cost_cap_usd" in reason

    # Tiny token_cap -> 80% warning then token_cap limit reached
    tok_limits = Limits(max_steps=10, token_cap=10)
    tok_state = LoopState(run_id="r2", task_id="t2", started_at=100.0)
    tok_state.record_usage(Usage(input_tokens=8, output_tokens=0))
    assert check_budget_warning(tok_state, tok_limits) is not None
    tok_state.record_usage(Usage(input_tokens=2, output_tokens=0))
    tok_reason = check_limits(tok_state, tok_limits, now=101.0)
    assert tok_reason is not None and "token_cap" in tok_reason


def test_run_agent_emits_budget_warning_once_and_suspends_on_cost_cap(
    tmp_path: Path,
) -> None:
    from backend.harness.usage import ModelPrice, PriceTable
    from backend.schemas.config import Limits

    ws = tmp_path / "ws"
    ws.mkdir()
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())

    prices = PriceTable(
        models={"cheap-coder": ModelPrice(input_per_1m_usd=1000.0, output_per_1m_usd=1000.0)}
    )
    # 8 tokens = $0.008 (80% of $0.01) -> budget_warning; +2 tokens = $0.010 -> blocked
    fake = FakeModelAdapter(
        [
            ModelReply(
                text="step 1",
                usage=Usage(input_tokens=4, output_tokens=4, cost_usd=0.0),
                stop_reason="stop",
            ),
            ModelReply(
                text="step 2",
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
                stop_reason="stop",
            ),
            ModelReply(
                text="unreachable",
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
                stop_reason="stop",
            ),
        ]
    )
    events: list[tuple[str, dict[str, Any]]] = []
    res = run_agent(
        make_config(
            tools=["read", "finish"],
            limits=Limits(max_steps=10, token_cap=1000, cost_cap_usd=0.01),
        ),
        TaskInput(),
        RunContext(
            model=fake,
            tools=reg,
            policy=FakePolicy(),
            events=lambda k, d: events.append((k, d)),
        ),
        workspace=str(ws),
        prices=prices,
    )
    assert res.status == "blocked"
    assert "cost_cap_usd" in res.reason
    warnings = [d for k, d in events if k == "budget_warning"]
    assert len(warnings) == 1
    assert warnings[0]["cost_cap_usd"] == 0.01


def test_resume_preserves_total_cost_usd_and_budget_warned(tmp_path: Path) -> None:
    from backend.harness.events.jsonl import JsonlEventLogger
    from backend.harness.loop.resume import resume_run
    from backend.schemas.config import Limits

    ws = tmp_path / "ws"
    ws.mkdir()
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())

    cfg = make_config(
        tools=["read", "finish"],
        limits=Limits(max_steps=10, token_cap=1000, cost_cap_usd=0.01),
    )
    log_path = tmp_path / "run.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_cost_resume")
    logger.emit(
        "session_started",
        {"step": 0, "agent": cfg.name, "model": cfg.model, "run_id": "run_cost_resume"},
    )
    logger.emit(
        "model_call",
        {
            "step": 1,
            "model": cfg.model,
            "input_tokens": 10,
            "output_tokens": 5,
            "cost_usd": 0.0085,
            "reply": ModelReply(
                text="step 1",
                usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.0085),
                stop_reason="stop",
            ).model_dump(mode="json"),
            "loop_state": {
                "steps": 1,
                "total_tokens": 15,
                "elapsed_s": 1.0,
                "paused_seconds": 0.0,
                "nudges": 0,
                "consecutive_nudges": 0,
                "failed_finishes": 0,
                "consecutive_same_error": 0,
                "last_error": None,
                "total_cost_usd": 0.0085,
                "budget_warned": True,
            },
        },
    )
    logger.emit(
        "budget_warning",
        {"step": 1, "tokens_used": 15, "token_cap": 1000, "cost_usd": 0.0085, "cost_cap_usd": 0.01},
    )

    # Resume: next call adds $0.002 -> total $0.0105 >= $0.01 -> blocked, NO duplicate warning
    fake_resumed = FakeModelAdapter(
        [
            ModelReply(
                text="step 2",
                usage=Usage(input_tokens=5, output_tokens=5, cost_usd=0.002),
                stop_reason="stop",
            )
        ]
    )
    resumed_events: list[tuple[str, dict[str, Any]]] = []
    res = resume_run(
        log_path,
        cfg,
        TaskInput(),
        RunContext(
            model=fake_resumed,
            tools=reg,
            policy=FakePolicy(),
            events=lambda k, d: resumed_events.append((k, d)),
        ),
        workspace=str(ws),
    )
    assert res.status == "blocked"
    assert "cost_cap_usd" in res.reason
    assert [k for k, _ in resumed_events if k == "budget_warning"] == []


def test_model_error_routing_server_rate_limit_blocked_others_failed(tmp_path: Path) -> None:
    from backend.harness.adapters.openai_compat import (
        AdapterError,
        RateLimitError,
        ServerError,
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())

    class _RaisingModel:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def call(self, *args: Any, **kwargs: Any) -> ModelReply:
            raise self._exc

    for exc in (RateLimitError("429"), ServerError("502")):
        res = run_agent(
            make_config(tools=["read", "finish"]),
            TaskInput(),
            RunContext(model=_RaisingModel(exc), tools=reg, policy=FakePolicy()),
            workspace=str(ws),
        )
        assert res.status == "blocked"

    res_fail = run_agent(
        make_config(tools=["read", "finish"]),
        TaskInput(),
        RunContext(model=_RaisingModel(AdapterError("bad request")), tools=reg, policy=FakePolicy()),
        workspace=str(ws),
    )
    assert res_fail.status == "failed"


def test_context_too_long_trims_and_retries_once_else_blocks(tmp_path: Path) -> None:
    from backend.harness.adapters.openai_compat import ContextTooLongError

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "big.txt").write_text("X" * 500, encoding="utf-8")
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())

    # Case 1: has trimmable tool output -> force trims, retries once, finishes done
    class _TrimThenFinishModel:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, messages: list[dict[str, Any]], *args: Any, **kwargs: Any) -> ModelReply:
            self.calls += 1
            if self.calls == 1:
                return ModelReply(
                    tool_calls=[ToolCall(id="c1", name="read", args={"path": "big.txt"})],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    stop_reason="tool_calls",
                )
            if self.calls == 2:
                raise ContextTooLongError("too long")
            return ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="finish",
                        args={"run_id": "r1", "task_id": "t1", "status": "done", "summary": "trimmed ok"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )

    res_ok = run_agent(
        make_config(tools=["read", "finish"]),
        TaskInput(),
        RunContext(model=_TrimThenFinishModel(), tools=reg, policy=FakePolicy()),
        workspace=str(ws),
    )
    assert res_ok.status == "done"

    # Case 2: nothing trimmable on step 1 -> blocks immediately without retrying
    class _UntrimmableModel:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, *args: Any, **kwargs: Any) -> ModelReply:
            self.calls += 1
            raise ContextTooLongError("too long")

    m2 = _UntrimmableModel()
    res_blk = run_agent(
        make_config(tools=["read", "finish"]),
        TaskInput(),
        RunContext(model=m2, tools=reg, policy=FakePolicy()),
        workspace=str(ws),
    )
    assert res_blk.status == "blocked"
    assert "context_too_long" in res_blk.reason
    assert m2.calls == 1


def test_malformed_tool_call_records_failed_step_and_replays_on_resume(
    tmp_path: Path,
) -> None:
    from backend.harness.adapters.openai_compat import MalformedToolCallError
    from backend.harness.events.jsonl import JsonlEventLogger
    from backend.harness.loop.resume import resume_run

    ws = tmp_path / "ws"
    ws.mkdir()
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())
    cfg = make_config(tools=["read", "finish"])
    log_path = tmp_path / "malformed.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_malformed")

    class _MalformedOnceModel:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, *args: Any, **kwargs: Any) -> ModelReply:
            self.calls += 1
            if self.calls == 1:
                raise MalformedToolCallError("bad json")
            return ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c_fin",
                        name="finish",
                        args={"run_id": "run_malformed", "task_id": "t1", "status": "done", "summary": "recovered"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )

    # First run: step 1 raises MalformedToolCallError, step 2 recovers and finishes
    res = run_agent(
        cfg,
        TaskInput(),
        RunContext(model=_MalformedOnceModel(), tools=reg, policy=FakePolicy(), events=logger),
        workspace=str(ws),
        run_id="run_malformed",
    )
    assert res.status == "done"

    # Now truncate log right after the malformed_tool_call error (simulating crash before step 2)
    lines = log_path.read_text(encoding="utf-8").splitlines()
    err_idx = next(i for i, ln in enumerate(lines) if '"malformed_tool_call"' in ln)
    crash_log = tmp_path / "crash.jsonl"
    crash_log.write_text("\n".join(lines[: err_idx + 1]) + "\n", encoding="utf-8")

    fake_resume = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c_fin2",
                        name="finish",
                        args={"run_id": "run_malformed", "task_id": "t1", "status": "done", "summary": "resumed ok"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ]
    )
    res2 = resume_run(
        crash_log,
        cfg,
        TaskInput(),
        RunContext(model=fake_resume, tools=reg, policy=FakePolicy()),
        workspace=str(ws),
    )
    assert res2.status == "done"
    assert any(
        "Malformed tool call: bad json" in str(m.get("content", ""))
        for m in fake_resume.calls[0].messages
    )


def test_sandbox_crash_restarts_once_and_fails_when_none_or_double_crash(
    tmp_path: Path,
) -> None:
    from backend.harness.sandbox.local import SandboxCrashedError

    ws = tmp_path / "ws"
    ws.mkdir()

    class _CrashOnceTool:
        name = "run"
        description = "run"
        input_model = ToolCall  # unused in FakeTool-like stub; use RunInput

        def __init__(self, fail_times: int) -> None:
            from backend.harness.tools.run import RunInput

            self.input_model = RunInput
            self._left = fail_times

        def run(self, args: Any, workspace: str) -> Any:
            from backend.schemas.tool import ToolResult

            if self._left > 0:
                self._left -= 1
                raise SandboxCrashedError("container died")
            return ToolResult(ok=True, output="recovered")

    class _FakeSandbox:
        def __init__(self, fail_restart: bool = False) -> None:
            self.restarts = 0
            self._fail_restart = fail_restart

        def start(self, workspace: str, image: str = "local") -> None:
            pass

        def restart(self) -> None:
            self.restarts += 1
            if self._fail_restart:
                raise RuntimeError("restart failed")

        def exec(self, cmd: list[str], timeout_s: int) -> Any:
            raise AssertionError("unused")

        def stop(self) -> None:
            pass

    # 1. Crash once -> restart() -> retry succeeds -> done
    reg1 = ToolRegistry()
    reg1.register(_CrashOnceTool(fail_times=1))
    reg1.register(FinishTool())
    sb1 = _FakeSandbox()
    fake1 = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="run", args={"cmd": ["echo", "hi"]})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="finish",
                        args={"run_id": "r1", "task_id": "t1", "status": "done", "summary": "ok"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    res1 = run_agent(
        make_config(tools=["run", "finish"]),
        TaskInput(),
        RunContext(model=fake1, tools=reg1, policy=FakePolicy(), sandbox=sb1),
        workspace=str(ws),
    )
    assert res1.status == "done"
    assert sb1.restarts == 1

    # 2. ctx.sandbox is None -> failed
    reg2 = ToolRegistry()
    reg2.register(_CrashOnceTool(fail_times=1))
    reg2.register(FinishTool())
    res2 = run_agent(
        make_config(tools=["run", "finish"]),
        TaskInput(),
        RunContext(
            model=FakeModelAdapter(
                [
                    ModelReply(
                        tool_calls=[ToolCall(id="c1", name="run", args={"cmd": ["echo", "hi"]})],
                        usage=Usage(input_tokens=10, output_tokens=5),
                        stop_reason="tool_calls",
                    )
                ]
            ),
            tools=reg2,
            policy=FakePolicy(),
            sandbox=None,
        ),
        workspace=str(ws),
    )
    assert res2.status == "failed"

    # 3. Double crash after restart() -> failed
    reg3 = ToolRegistry()
    reg3.register(_CrashOnceTool(fail_times=2))
    reg3.register(FinishTool())
    sb3 = _FakeSandbox()
    res3 = run_agent(
        make_config(tools=["run", "finish"]),
        TaskInput(),
        RunContext(
            model=FakeModelAdapter(
                [
                    ModelReply(
                        tool_calls=[ToolCall(id="c1", name="run", args={"cmd": ["echo", "hi"]})],
                        usage=Usage(input_tokens=10, output_tokens=5),
                        stop_reason="tool_calls",
                    )
                ]
            ),
            tools=reg3,
            policy=FakePolicy(),
            sandbox=sb3,
        ),
        workspace=str(ws),
    )
    assert res3.status == "failed"
    assert sb3.restarts == 1


def test_command_timeout_hint_and_h5_12_rows(tmp_path: Path) -> None:
    from backend.harness.tools.run import RunInput, RunTool
    from backend.schemas.config import Limits
    from backend.schemas.sandbox import ExecResult

    ws = tmp_path / "ws"
    ws.mkdir()

    class _TimeoutSandbox:
        def start(self, workspace: str, image: str = "local") -> None:
            pass

        def restart(self) -> None:
            pass

        def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
            return ExecResult(exit_code=-1, stdout="", stderr="", timed_out=True, duration_s=1.0)

        def stop(self) -> None:
            pass

    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(RunTool(_TimeoutSandbox()))
    reg.register(FinishTool())

    class _DenyReadPolicy(FakePolicy):
        def check(self, agent: str, call: ToolCall) -> Decision:
            if call.name == "read" and call.args.get("path") == "a.txt":
                return Decision(action="deny", reason="blocked_for_test")
            return Decision(action="allow")

    fake = FakeModelAdapter(
        [
            # 1. Command timeout -> hint to narrow the command
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="run", args={"cmd": ["pytest"]})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            # 2. Invalid tool arguments -> error returned to model
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="read", args={})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            # 3. Permission denied -> reason returned to model
            ModelReply(
                tool_calls=[ToolCall(id="c3", name="read", args={"path": "a.txt"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            # 4. Same error repeated -> suspend (blocked)
            ModelReply(
                tool_calls=[ToolCall(id="c4", name="read", args={"path": "a.txt"})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    assert RunInput is not None
    res = run_agent(
        make_config(tools=["read", "run", "finish"], limits=Limits(max_steps=10, token_cap=5000)),
        TaskInput(),
        RunContext(model=fake, tools=reg, policy=_DenyReadPolicy()),
        workspace=str(ws),
    )
    assert res.status == "blocked"
    assert "repeated_error" in res.reason
    tool_msgs = [m for m in fake.calls[3].messages if m.get("role") == "tool"]
    assert any("narrow the command" in str(m.get("content", "")).lower() for m in tool_msgs)
    assert any("blocked_for_test" in str(m.get("content", "")) for m in tool_msgs)


def test_finish_checks_sandbox_crash_restarts_once_then_fails(tmp_path: Path) -> None:
    from backend.harness.sandbox.local import SandboxCrashedError
    from backend.schemas.config import Limits
    from backend.schemas.sandbox import CheckResult, ExecResult

    ws = tmp_path / "ws"
    ws.mkdir()

    class _CrashOnceSandbox:
        def __init__(self, *, fail_after_restart: bool) -> None:
            self.restarts = 0
            self.fail_after_restart = fail_after_restart

        def start(self, workspace: str, image: str = "") -> None:
            pass

        def restart(self) -> None:
            self.restarts += 1

        def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
            return ExecResult(exit_code=0, stdout="ok", stderr="", timed_out=False, duration_s=0.1)

        def stop(self) -> None:
            pass

    def _finish_reply() -> FakeModelAdapter:
        return FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[
                        ToolCall(
                            id="f1",
                            name="finish",
                            args={
                                "run_id": "r1",
                                "task_id": "t1",
                                "status": "done",
                                "summary": "done",
                            },
                        )
                    ],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    stop_reason="tool_calls",
                )
            ]
        )

    # 1. First finish check crashes -> restart once -> retry succeeds -> done.
    sb_recover = _CrashOnceSandbox(fail_after_restart=False)
    calls_recover = 0

    def _check_recover(checks: list[str], sandbox: Any) -> list[CheckResult]:
        nonlocal calls_recover
        calls_recover += 1
        if calls_recover == 1:
            raise SandboxCrashedError("container died during checks")
        return [CheckResult(name="pytest", passed=True, output="1 passed", duration_s=0.1)]

    reg1 = ToolRegistry()
    reg1.register(FinishTool())
    res1 = run_agent(
        make_config(tools=["finish"], checks=["pytest -q"], limits=Limits(max_steps=5, token_cap=5000)),
        TaskInput(),
        RunContext(model=_finish_reply(), tools=reg1, policy=FakePolicy(), sandbox=sb_recover),
        workspace=str(ws),
        check_runner=_check_recover,
    )
    assert res1.status == "done"
    assert sb_recover.restarts == 1
    assert calls_recover == 2

    # 2. Crashes again after restart -> fails the run.
    sb_double = _CrashOnceSandbox(fail_after_restart=True)
    calls_double = 0

    def _check_double(checks: list[str], sandbox: Any) -> list[CheckResult]:
        nonlocal calls_double
        calls_double += 1
        raise SandboxCrashedError("container died again")

    reg2 = ToolRegistry()
    reg2.register(FinishTool())
    res2 = run_agent(
        make_config(tools=["finish"], checks=["pytest -q"], limits=Limits(max_steps=5, token_cap=5000)),
        TaskInput(),
        RunContext(model=_finish_reply(), tools=reg2, policy=FakePolicy(), sandbox=sb_double),
        workspace=str(ws),
        check_runner=_check_double,
    )
    assert res2.status == "failed"
    assert sb_double.restarts == 1
    assert calls_double == 2
