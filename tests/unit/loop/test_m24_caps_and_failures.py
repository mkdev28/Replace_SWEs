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
