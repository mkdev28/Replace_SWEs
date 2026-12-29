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
