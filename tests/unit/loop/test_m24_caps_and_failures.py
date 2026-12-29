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
