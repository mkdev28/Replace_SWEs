from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.harness.approvals import ApprovalManager, ApprovalRecord, ApprovalRequest
from backend.harness.oh.tools import (
    AdapterState,
    agent_tool_kwargs,
    build_openhands_tools,
    ensure_isolated_home,
)
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.sandbox.local import LocalSandbox
from backend.harness.tools.edit import EditTool
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.read import ReadTool
from backend.harness.tools.registry import ToolRegistry
from backend.harness.tools.run import RunTool
from backend.harness.tools.search import SearchTool
from backend.harness.tools.write import WriteTool
from backend.schemas.model import ToolCall
from backend.schemas.run import RunResult
from backend.schemas.tool import ToolResult

# Enforce HOME/USERPROFILE isolation BEFORE importing openhands.
ensure_isolated_home()

from openhands.sdk import (
    Agent,
    Conversation,
    ConversationExecutionStatus,
    Message,
    TextContent,
)
from openhands.sdk.event import ActionEvent
from openhands.sdk.llm.message import MessageToolCall
from openhands.sdk.testing import TestLLM


def _make_registry(output_model: type[BaseModel] = RunResult) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(WriteTool())
    reg.register(EditTool())
    reg.register(SearchTool())
    reg.register(RunTool(LocalSandbox()))
    reg.register(FinishTool(output_model=output_model))
    return reg


def _write_policy(path: Path, data: dict[str, Any]) -> PolicyEngine:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return PolicyEngine(load_policy(path))


def _allow_all_policy(tmp_path: Path, name: str = "policy.json") -> PolicyEngine:
    return _write_policy(
        tmp_path / name,
        {
            "agent": "developer",
            "tools": {
                "read": {"allow": ["**"], "ask": [], "deny": []},
                "search": {"allow": ["**"], "ask": [], "deny": []},
                "write": {"allow": ["**"], "ask": [], "deny": []},
                "edit": {"allow": ["**"], "ask": [], "deny": []},
                "run": {"allow_commands": ["python", "echo"], "ask": [], "deny": []},
                "finish": {"allow": True},
            },
        },
    )


def _run_with_llm(
    tmp_path: Path,
    *,
    registry: ToolRegistry,
    policy: PolicyEngine,
    messages: list[Message],
    approvals: Any = None,
    events: list[tuple[str, dict[str, Any]]] | None = None,
    workspace: Path | None = None,
) -> tuple[Conversation, AdapterState, list[Any]]:
    real_ws = workspace or (tmp_path / "real_ws")
    real_ws.mkdir(parents=True, exist_ok=True)
    oh_ws = tmp_path / f"oh_ws_{len(list(tmp_path.glob('oh_ws_*')))}"
    oh_ws.mkdir(parents=True, exist_ok=True)

    def _emit(kind: str, data: dict[str, Any]) -> None:
        if events is not None:
            events.append((kind, data))

    oh_tools, state = build_openhands_tools(
        registry,
        workspace=str(real_ws),
        agent_name="developer",
        policy=policy,
        approvals=approvals,
        events=_emit,
    )
    llm = TestLLM.from_messages(messages)
    agent = Agent(llm=llm, tools=oh_tools, **agent_tool_kwargs())
    oh_events: list[Any] = []
    conv = Conversation(
        agent=agent,
        workspace=str(oh_ws),
        callbacks=[oh_events.append],
        max_iteration_per_run=10,
        visualizer=None,
    )
    try:
        conv.send_message("Run the requested tools.")
        conv.run()
        return conv, state, oh_events
    finally:
        conv.close()


def test_all_six_tools_succeed_and_only_our_tools_visible(tmp_path: Path) -> None:
    ws = tmp_path / "real_ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("alpha\nbeta\n", encoding="utf-8")

    policy = _allow_all_policy(tmp_path)
    sandbox = LocalSandbox()
    sandbox.start(str(ws), "local")
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(WriteTool())
    reg.register(EditTool())
    reg.register(SearchTool())
    reg.register(RunTool(sandbox))
    reg.register(FinishTool())
    finish_args = RunResult(
        run_id="r1",
        task_id="t1",
        status="done",
        summary="all 6 tools ran",
        changed_files=["created.txt"],
    ).model_dump()

    messages = [
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                MessageToolCall(
                    id="c_read",
                    name="read",
                    arguments=json.dumps({"path": "hello.txt"}),
                    origin="completion",
                ),
                MessageToolCall(
                    id="c_search",
                    name="search",
                    arguments=json.dumps({"pattern": "beta", "path": "."}),
                    origin="completion",
                ),
                MessageToolCall(
                    id="c_write",
                    name="write",
                    arguments=json.dumps({"path": "created.txt", "content": "one\n"}),
                    origin="completion",
                ),
                MessageToolCall(
                    id="c_run",
                    name="run",
                    arguments=json.dumps({"cmd": ["python", "-c", "print('ok_run')"]}),
                    origin="completion",
                ),
            ],
        ),
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                MessageToolCall(
                    id="c_edit",
                    name="edit",
                    arguments=json.dumps(
                        {"path": "created.txt", "old_text": "one", "new_text": "two"}
                    ),
                    origin="completion",
                ),
            ],
        ),
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                MessageToolCall(
                    id="c_finish",
                    name="finish",
                    arguments=json.dumps(finish_args),
                    origin="completion",
                )
            ],
        ),
    ]

    events: list[tuple[str, dict[str, Any]]] = []
    try:
        conv, state, _ = _run_with_llm(
            tmp_path,
            registry=reg,
            policy=policy,
            messages=messages,
            events=events,
            workspace=ws,
        )
    finally:
        sandbox.stop()

    assert sorted(conv.agent.tools_map.keys()) == [
        "edit",
        "finish",
        "read",
        "run",
        "search",
        "write",
    ]
    assert state.finish_succeeded is True
    assert state.finish_error is None
    assert state.changed_files == ["created.txt"]
    assert (ws / "created.txt").read_text(encoding="utf-8") == "two\n"

    tool_results = [data for kind, data in events if kind == "tool_result"]
    assert len(tool_results) == 6
    assert all(r["ok"] is True for r in tool_results)


def test_model_visible_schema_matches_input_model_without_extra_sdk_fields(
    tmp_path: Path,
) -> None:
    policy = _allow_all_policy(tmp_path)
    reg = _make_registry()
    oh_tools, _ = build_openhands_tools(
        reg,
        workspace=str(tmp_path),
        agent_name="developer",
        policy=policy,
    )
    agent = Agent(llm=TestLLM.from_messages([]), tools=oh_tools, **agent_tool_kwargs())
    oh_ws = tmp_path / "oh_ws"
    oh_ws.mkdir()
    conv = Conversation(agent=agent, workspace=str(oh_ws), visualizer=None)
    try:
        conv.send_message("inspect")
        for name, td in conv.agent.tools_map.items():
            openai_tool = td.to_openai_tool(
                add_security_risk_prediction=conv.agent.include_security_risk_prediction,
                add_summary=conv.agent.include_action_summary,
            )
            props = sorted((openai_tool["function"]["parameters"].get("properties") or {}).keys())
            expected = sorted(reg.get(name).input_model.model_fields.keys())
            assert props == expected
            assert "security_risk" not in props
    finally:
        conv.close()


def test_bad_args_rejected_before_executor_and_extra_args_ignored(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "real_ws"
    ws.mkdir()
    (ws / "sample.txt").write_text("hello extra\n", encoding="utf-8")
    policy = _allow_all_policy(tmp_path)
    reg = _make_registry()

    # 1. Missing required args ('path' and 'content' for write) rejected before executor.
    messages_bad = [
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                MessageToolCall(
                    id="c_bad",
                    name="write",
                    arguments=json.dumps({}),
                    origin="completion",
                ),
            ],
        ),
        Message(role="assistant", content=[TextContent(text="done")]),
    ]
    events_bad: list[tuple[str, dict[str, Any]]] = []
    _, _, oh_events_bad = _run_with_llm(
        tmp_path / "bad_case",
        registry=reg,
        policy=policy,
        messages=messages_bad,
        events=events_bad,
        workspace=ws,
    )
    assert events_bad == []
    err_events = [e for e in oh_events_bad if type(e).__name__ == "AgentErrorEvent"]
    assert len(err_events) == 1

    # 2. Extra args on read (e.g. line_start, line_end) are ignored like ReadInput.
    messages_extra = [
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                MessageToolCall(
                    id="c_extra",
                    name="read",
                    arguments=json.dumps({"path": "sample.txt", "line_start": 1, "line_end": 5}),
                    origin="completion",
                ),
            ],
        ),
        Message(role="assistant", content=[TextContent(text="done")]),
    ]
    events_extra: list[tuple[str, dict[str, Any]]] = []
    _, _, oh_events_extra = _run_with_llm(
        tmp_path / "extra_case",
        registry=reg,
        policy=policy,
        messages=messages_extra,
        events=events_extra,
        workspace=ws,
    )
    assert [e for e in oh_events_extra if type(e).__name__ == "AgentErrorEvent"] == []
    tool_results = [data for kind, data in events_extra if kind == "tool_result"]
    assert len(tool_results) == 1
    assert tool_results[0]["ok"] is True


def test_finish_failure_deny_and_reject_never_mark_finish_succeeded(
    tmp_path: Path,
) -> None:
    class FailingFinishTool:
        name = "finish"
        description = "Finish tool that fails."
        input_model = RunResult

        def run(self, args: BaseModel, workspace: str) -> ToolResult:
            return ToolResult(ok=False, output="Invalid finish output: failed check")

    reg_err = ToolRegistry()
    reg_err.register(FailingFinishTool())

    # 1. finish returns ok=False -> OpenHands still stops,
    #    but state.finish_succeeded MUST remain False.
    policy_allow = _allow_all_policy(tmp_path, "allow.json")
    _, state_err, _ = _run_with_llm(
        tmp_path / "case_err",
        registry=reg_err,
        policy=policy_allow,
        messages=[
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    MessageToolCall(
                        id="c_fin_err",
                        name="finish",
                        arguments=json.dumps(
                            {
                                "run_id": "r1",
                                "task_id": "t1",
                                "status": "done",
                                "summary": "ok",
                            }
                        ),
                        origin="completion",
                    )
                ],
            ),
        ],
    )
    assert state_err.finish_succeeded is False
    assert state_err.finish_error == "Invalid finish output: failed check"

    reg = _make_registry()

    # 2. finish denied by policy
    policy_deny = _write_policy(
        tmp_path / "deny_finish.json",
        {
            "agent": "developer",
            "tools": {"finish": {"allow": False}},
        },
    )
    valid_finish = RunResult(
        run_id="r1", task_id="t1", status="done", summary="ok"
    ).model_dump()
    _, state_deny, _ = _run_with_llm(
        tmp_path / "case_deny",
        registry=reg,
        policy=policy_deny,
        messages=[
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    MessageToolCall(
                        id="c_fin_deny",
                        name="finish",
                        arguments=json.dumps(valid_finish),
                        origin="completion",
                    )
                ],
            )
        ],
    )
    assert state_deny.finish_succeeded is False
    assert state_deny.finish_error and "Denied by policy" in state_deny.finish_error


def test_approval_pending_pauses_and_blocks_remaining_batch_calls(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "real_ws"
    ws.mkdir()
    (ws / "note.txt").write_text("hello", encoding="utf-8")

    policy = _write_policy(
        tmp_path / "ask_write.json",
        {
            "agent": "developer",
            "tools": {
                "read": {"allow": ["**"], "ask": [], "deny": []},
                "write": {"allow": [], "ask": ["**"], "deny": []},
            },
        },
    )
    reg = _make_registry()
    approvals = ApprovalManager(audit_path=tmp_path / "audit.jsonl")

    pending_seen: list[ApprovalRequest] = []
    oh_tools, state = build_openhands_tools(
        reg,
        workspace=str(ws),
        agent_name="developer",
        policy=policy,
        approvals=approvals,
        on_approval_pending=pending_seen.append,
    )
    llm = TestLLM.from_messages(
        [
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    MessageToolCall(
                        id="c1",
                        name="write",
                        arguments=json.dumps({"path": "new.txt", "content": "x"}),
                        origin="completion",
                    ),
                    MessageToolCall(
                        id="c2",
                        name="read",
                        arguments=json.dumps({"path": "note.txt"}),
                        origin="completion",
                    ),
                ],
            ),
            Message(role="assistant", content=[TextContent(text="should not run")]),
        ]
    )
    agent = Agent(llm=llm, tools=oh_tools, **agent_tool_kwargs())
    oh_ws = tmp_path / "oh_ws"
    oh_ws.mkdir()
    conv = Conversation(agent=agent, workspace=str(oh_ws), visualizer=None)
    try:
        conv.send_message("go")
        conv.run()
        assert conv.state.execution_status == ConversationExecutionStatus.PAUSED
        assert state.approval_pending is not None
        assert len(pending_seen) == 1
        assert not (ws / "new.txt").exists()
        assert llm.remaining_responses == 1
    finally:
        conv.close()


def test_approved_ask_executes_tool_via_responder(tmp_path: Path) -> None:
    ws = tmp_path / "real_ws"
    ws.mkdir()
    policy = _write_policy(
        tmp_path / "ask_write.json",
        {
            "agent": "developer",
            "tools": {"write": {"allow": [], "ask": ["**"], "deny": []}},
        },
    )
    reg = _make_registry()

    def approve_responder(req: ApprovalRequest) -> ApprovalRecord:
        return ApprovalRecord(
            request_id=req.request_id,
            tool=req.tool,
            decision="approve",
            decided_by="human_B",
            decided_at="2026-12-28T00:00:00Z",
            note="looks safe",
        )

    approvals = ApprovalManager(
        audit_path=tmp_path / "audit.jsonl",
        responder=approve_responder,
    )
    _, state, _ = _run_with_llm(
        tmp_path,
        registry=reg,
        policy=policy,
        approvals=approvals,
        workspace=ws,
        messages=[
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    MessageToolCall(
                        id="c1",
                        name="write",
                        arguments=json.dumps({"path": "approved.txt", "content": "ok"}),
                        origin="completion",
                    )
                ],
            ),
            Message(role="assistant", content=[TextContent(text="done")]),
        ],
    )
    assert (ws / "approved.txt").read_text(encoding="utf-8") == "ok"
    assert state.changed_files == ["approved.txt"]


def test_two_runs_isolated_and_action_events_reload_without_duplicate_class(
    tmp_path: Path,
) -> None:
    class AltFinishModel(BaseModel):
        verdict: str = Field(min_length=1)

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    (ws1 / "f.txt").write_text("from_ws1", encoding="utf-8")
    (ws2 / "f.txt").write_text("from_ws2", encoding="utf-8")

    p1 = _allow_all_policy(tmp_path, "p1.json")
    p2 = _write_policy(
        tmp_path / "p2.json",
        {
            "agent": "developer",
            "tools": {
                "read": {"allow": [], "ask": [], "deny": ["**"]},
                "finish": {"allow": True},
            },
        },
    )

    reg1 = _make_registry(RunResult)
    reg2 = _make_registry(AltFinishModel)

    tools1, _state1 = build_openhands_tools(
        reg1, workspace=str(ws1), agent_name="developer", policy=p1
    )
    tools2, state2 = build_openhands_tools(
        reg2, workspace=str(ws2), agent_name="developer", policy=p2
    )

    agent1 = Agent(
        llm=TestLLM.from_messages(
            [
                Message(
                    role="assistant",
                    content=[],
                    tool_calls=[
                        MessageToolCall(
                            id="r1",
                            name="read",
                            arguments=json.dumps({"path": "f.txt"}),
                            origin="completion",
                        )
                    ],
                ),
                Message(role="assistant", content=[TextContent(text="done1")]),
            ]
        ),
        tools=tools1,
        **agent_tool_kwargs(),
    )
    agent2 = Agent(
        llm=TestLLM.from_messages(
            [
                Message(
                    role="assistant",
                    content=[],
                    tool_calls=[
                        MessageToolCall(
                            id="r2",
                            name="read",
                            arguments=json.dumps({"path": "f.txt"}),
                            origin="completion",
                        ),
                        MessageToolCall(
                            id="f2",
                            name="finish",
                            arguments=json.dumps({"verdict": "pass"}),
                            origin="completion",
                        ),
                    ],
                ),
            ]
        ),
        tools=tools2,
        **agent_tool_kwargs(),
    )

    oh1 = tmp_path / "oh1"
    oh2 = tmp_path / "oh2"
    oh1.mkdir()
    oh2.mkdir()
    ev1: list[Any] = []
    ev2: list[Any] = []
    c1 = Conversation(agent=agent1, workspace=str(oh1), callbacks=[ev1.append], visualizer=None)
    c2 = Conversation(agent=agent2, workspace=str(oh2), callbacks=[ev2.append], visualizer=None)
    try:
        c1.send_message("go1")
        c2.send_message("go2")
        c1.run()
        c2.run()
    finally:
        c1.close()
        c2.close()

    # Run 1 succeeded (was NOT overwritten by Run 2's deny policy or workspace)
    obs1 = [e for e in ev1 if type(e).__name__ == "ObservationEvent"]
    assert len(obs1) == 1
    assert "from_ws1" in obs1[0].observation.text

    # Run 2 denied read, succeeded on AltFinishModel
    obs2 = [e for e in ev2 if type(e).__name__ == "ObservationEvent"]
    assert obs2[0].observation.is_error is True
    assert state2.finish_succeeded is True
    assert state2.finish_output == {"verdict": "pass"}

    # Reload every ActionEvent with model_validate -> must NOT raise Duplicate class definition
    for event in [*ev1, *ev2]:
        if isinstance(event, ActionEvent):
            reloaded = ActionEvent.model_validate(event.model_dump())
            assert reloaded.tool_name == event.tool_name


def test_secret_scrubbing_in_events_and_exception_safety(tmp_path: Path) -> None:
    class SecretEchoInput(BaseModel):
        api_key: str
        note: str

    class SecretEchoTool:
        name = "secret_echo"
        description = "Test tool with secret-like argument."
        input_model = SecretEchoInput

        def run(self, args: BaseModel, workspace: str) -> ToolResult:
            raise RuntimeError("boom with gsk_secret_token_value")

    reg = ToolRegistry()
    reg.register(SecretEchoTool())
    _write_policy(
        tmp_path / "p.json",
        {
            "agent": "developer",
            "tools": {"read": {"allow": ["**"], "ask": [], "deny": []}},
        },
    )

    # Use a simple allow policy via custom check? PolicyEngine default-denies unknown tools,
    # so test secret scrubbing via write tool + api_key-like content/args or mock policy.
    class AllowAllPolicy:
        def check(self, agent: str, call: ToolCall) -> Any:
            from backend.schemas.policy import Decision

            return Decision(action="allow", reason="")

    events: list[tuple[str, dict[str, Any]]] = []
    _run_with_llm(
        tmp_path,
        registry=reg,
        policy=AllowAllPolicy(),  # type: ignore[arg-type]
        events=events,
        messages=[
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    MessageToolCall(
                        id="c1",
                        name="secret_echo",
                        arguments=json.dumps({"api_key": "gsk_raw_secret", "note": "hi"}),
                        origin="completion",
                    )
                ],
            ),
            Message(role="assistant", content=[TextContent(text="ok")]),
        ],
    )
    tool_call_ev = next(d for k, d in events if k == "tool_call")
    tool_res_ev = next(d for k, d in events if k == "tool_result")
    assert tool_call_ev["args"]["api_key"] == "***"
    assert tool_res_ev["args"]["api_key"] == "***"
    assert tool_res_ev["ok"] is False
    assert "gsk_secret_token_value" not in tool_res_ev["output"]


def test_build_openhands_tools_raises_if_openhands_imported_before_isolated_home(
    tmp_path: Path,
) -> None:
    code = (
        "import openhands.sdk; "
        "from backend.harness.oh.tools import build_openhands_tools; "
        "from backend.harness.tools.registry import ToolRegistry; "
        "from backend.harness.policy.engine import PolicyEngine; "
        "build_openhands_tools(ToolRegistry(), workspace='.', agent_name='developer', "
        "policy=PolicyEngine('policies/developer.yaml'))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "ensure_isolated_home()" in proc.stderr


def test_pause_and_resume_in_new_process_with_stable_tool_names(
    tmp_path: Path,
) -> None:
    import uuid

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("from_phase1\n", encoding="utf-8")
    oh_ws = tmp_path / "oh_ws"
    oh_ws.mkdir()
    persist = tmp_path / "persist"
    persist.mkdir()
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "agent": "developer",
                "tools": {"read": {"allow": ["**"], "ask": [], "deny": []}},
            }
        ),
        encoding="utf-8",
    )
    conv_id = str(uuid.uuid4())
    run_id = f"stable_{uuid.uuid4().hex[:8]}"

    phase1_code = f"""
import json, uuid
from backend.harness.oh.tools import agent_tool_kwargs, build_openhands_tools, ensure_isolated_home
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.tools.read import ReadTool
from backend.harness.tools.registry import ToolRegistry

ensure_isolated_home()
from openhands.sdk import Agent, AgentContext, Conversation
from openhands.sdk.llm import Message, TextContent
from openhands.sdk.llm.message import MessageToolCall
from openhands.sdk.testing import TestLLM

reg = ToolRegistry()
reg.register(ReadTool())
policy = PolicyEngine(load_policy({str(policy_path)!r}))
tools, _ = build_openhands_tools(reg, workspace={str(ws)!r}, agent_name="developer", policy=policy, run_id={run_id!r})
llm = TestLLM.from_messages([
    Message(role="assistant", content=[], tool_calls=[MessageToolCall(id="c1", name="read", arguments=json.dumps({{"path": "note.txt"}}), origin="completion")]),
    Message(role="assistant", content=[TextContent(text="unreachable")]),
])
agent = Agent(llm=llm, tools=tools, agent_context=AgentContext(load_user_skills=False, load_public_skills=False, load_project_skills=False, load_memory=False), **agent_tool_kwargs())
conv_ref = {{}}
def _on_ev(ev):
    if type(ev).__name__ == "ObservationEvent":
        conv_ref["c"].pause()
c = Conversation(agent=agent, workspace={str(oh_ws)!r}, persistence_dir={str(persist)!r}, conversation_id=uuid.UUID({conv_id!r}), callbacks=[_on_ev], delete_on_close=False, visualizer=None)
conv_ref["c"] = c
c.send_message("Start")
c.run()
c.close()
"""
    p1 = subprocess.run([sys.executable, "-c", phase1_code], capture_output=True, text=True, check=False)
    assert p1.returncode == 0, p1.stderr

    phase2_code = f"""
import uuid
from backend.harness.oh.tools import agent_tool_kwargs, build_openhands_tools, ensure_isolated_home
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.tools.read import ReadTool
from backend.harness.tools.registry import ToolRegistry

ensure_isolated_home()
from openhands.sdk import Agent, AgentContext, Conversation
from openhands.sdk.llm import Message, TextContent
from openhands.sdk.testing import TestLLM

reg = ToolRegistry()
reg.register(ReadTool())
policy = PolicyEngine(load_policy({str(policy_path)!r}))
tools, _ = build_openhands_tools(reg, workspace={str(ws)!r}, agent_name="developer", policy=policy, run_id={run_id!r})
llm = TestLLM.from_messages([Message(role="assistant", content=[TextContent(text="Resumed!")])])
agent = Agent(llm=llm, tools=tools, agent_context=AgentContext(load_user_skills=False, load_public_skills=False, load_project_skills=False, load_memory=False), **agent_tool_kwargs())
c = Conversation(agent=agent, workspace={str(oh_ws)!r}, persistence_dir={str(persist)!r}, conversation_id=uuid.UUID({conv_id!r}), delete_on_close=False, visualizer=None)
c.send_message("Continue")
c.run()
obs_texts = [getattr(getattr(e, "observation", None), "text", "") for e in c.state.events if type(e).__name__ == "ObservationEvent"]
c.close()
assert any("from_phase1" in t for t in obs_texts), obs_texts
"""
    p2 = subprocess.run([sys.executable, "-c", phase2_code], capture_output=True, text=True, check=False)
    assert p2.returncode == 0, p2.stderr
