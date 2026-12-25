import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.approvals import (
    ApprovalManager,
    ApprovalPending,
    ApprovalRecord,
    ApprovalRequest,
)
from backend.harness.loop.runner import run_agent
from backend.harness.sandbox.git_workspace import GitWorkspace
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext
from backend.schemas.sandbox import CheckResult
from backend.schemas.tool import ToolResult
from tests.unit.loop.fakes import FakePolicy, FakeTool, TaskInput, make_config


def _git_init_repo(tmp_path: Path) -> Path:
    import os
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    env = dict(os.environ)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_AUTHOR_NAME"] = "Init"
    env["GIT_AUTHOR_EMAIL"] = "init@local"
    env["GIT_COMMITTER_NAME"] = "Init"
    env["GIT_COMMITTER_EMAIL"] = "init@local"

    for args in (
        ("init", "-b", "main"),
        ("add", "-A"),
    ):
        if args == ("add", "-A"):
            (repo / "src").mkdir()
            (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
            (repo / "tests" / "protected").mkdir(parents=True)
            (repo / "tests" / "protected" / "test_p.py").write_text("assert True\n", encoding="utf-8")
        proc = subprocess.run(["git", *args], cwd=str(repo), env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return repo


class _WorkspaceTaskInput(BaseModel):
    task_id: str = "task_ws"
    workspace: str


def test_audit_path_inside_workspace_is_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(ValueError, match="outside workspace"):
        ApprovalManager(audit_path=ws / "audit.jsonl", workspace_root=ws)

    mgr = ApprovalManager(audit_path=tmp_path / "external_audit.jsonl")
    with pytest.raises(ValueError, match="outside workspace"):
        mgr.validate_audit_path(tmp_path)


def test_reload_pending_refuse_duplicates_and_harness_timestamp(tmp_path: Path) -> None:
    audit_file = tmp_path / "approvals.jsonl"
    events: list[tuple[str, dict[str, Any]]] = []

    mgr = ApprovalManager(
        events=lambda kind, data: events.append((kind, data)),
        audit_path=audit_file,
        project_id="proj_1",
    )
    call = ToolCall(
        id="c1",
        name="run",
        args={"cmd": "git push", "api_key": "super-secret-value"},
    )
    with pytest.raises(ApprovalPending) as exc_info:
        mgr.request(call, run_id="run_1", agent="developer", reason="needs approval", step=3)

    req_id = exc_info.value.request.request_id
    # Scrubbed args + tool name + project_id/step in event payload and JSONL log.
    assert events[0][0] == "permission_asked"
    assert events[0][1]["tool"] == "run"
    assert events[0][1]["args"]["api_key"] == "***"
    assert "super-secret-value" not in audit_file.read_text(encoding="utf-8")
    assert events[0][1]["project_id"] == "proj_1"
    assert events[0][1]["step"] == 3

    # Reload pending request in a brand-new manager instance.
    reloaded = ApprovalManager(
        events=lambda kind, data: events.append((kind, data)),
        audit_path=audit_file,
    )
    assert req_id in reloaded.pending_requests

    record = reloaded.record_decision(req_id, decision="approve", decided_by="alice", note="ok")
    assert record.decided_by == "alice"
    assert record.decision == "approve"
    assert record.decided_at  # harness-stamped
    assert req_id not in reloaded.pending_requests
    assert events[-1][0] == "permission_decided"
    assert events[-1][1]["project_id"] == "proj_1"
    assert events[-1][1]["step"] == 3

    # Duplicate decision refused.
    with pytest.raises(ValueError, match="already has a recorded decision"):
        reloaded.record_decision(req_id, decision="reject", decided_by="bob")

    # Blank approver refused.
    with pytest.raises(ValueError, match="decided_by"):
        reloaded.record_decision("missing", decision="approve", decided_by="  ")


def test_interactive_responder_overwrites_decided_at_and_fails_closed(tmp_path: Path) -> None:
    audit_file = tmp_path / "audit.jsonl"
    fake_ts = "1999-01-01T00:00:00+00:00"

    def good_responder(req: ApprovalRequest) -> ApprovalRecord:
        return ApprovalRecord(
            request_id=req.request_id,
            tool=req.tool,
            decision="approve",
            decided_by="human_a",
            decided_at=fake_ts,
        )

    mgr = ApprovalManager(audit_path=audit_file, responder=good_responder)
    res = mgr.request(ToolCall(id="c1", name="run", args={"cmd": "git push"}), run_id="r1")
    assert res.ok is True
    lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
    decision_entry = [line for line in lines if line["record_type"] == "decision"][-1]
    assert decision_entry["decided_at"] != fake_ts

    # Raising responder fails closed.
    def boom_responder(req: ApprovalRequest) -> ApprovalRecord:
        raise RuntimeError("UI offline")

    mgr_boom = ApprovalManager(audit_path=audit_file, responder=boom_responder)
    res_boom = mgr_boom.request(ToolCall(id="c2", name="run", args={"cmd": "git push"}))
    assert res_boom.ok is False
    assert "fail-closed" in res_boom.output

    # Blank decided_by in responder fails closed.
    def blank_responder(req: ApprovalRequest) -> ApprovalRecord:
        return ApprovalRecord(
            request_id=req.request_id,
            tool=req.tool,
            decision="approve",
            decided_by="   ",
            decided_at=fake_ts,
        )

    mgr_blank = ApprovalManager(audit_path=audit_file, responder=blank_responder)
    res_blank = mgr_blank.request(ToolCall(id="c3", name="run", args={"cmd": "git push"}))
    assert res_blank.ok is False


def test_loop_pauses_on_unattended_ask_and_legacy_callable_still_works() -> None:
    mgr = ApprovalManager()
    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="fake_tool", args={"value": "push"})],
                usage=Usage(input_tokens=1, output_tokens=1),
            ),
        ]
    )
    tool = FakeTool("fake_tool")
    policy = FakePolicy({"fake_tool": Decision(action="ask", reason="needs approval")})
    result = run_agent(
        make_config(),
        TaskInput(),
        RunContext(model=model, tools={"fake_tool": tool, "finish": FakeTool("finish")}, policy=policy, approvals=mgr),
    )
    assert result.status == "blocked"
    assert result.reason.startswith("waiting_for_approval: apr_")
    assert tool.invocations == []

    # Legacy callable approvals(call) compatibility.
    seen: list[str] = []

    def legacy_approvals(call: ToolCall) -> ToolResult:
        seen.append(call.name)
        return ToolResult(ok=True, output="allowed")

    model2 = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="fake_tool", args={"value": "push"})],
                usage=Usage(input_tokens=1, output_tokens=1),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"summary": "done"})],
                usage=Usage(input_tokens=1, output_tokens=1),
            ),
        ]
    )
    result2 = run_agent(
        make_config(),
        TaskInput(),
        RunContext(
            model=model2,
            tools={"fake_tool": tool, "finish": FakeTool("finish")},
            policy=policy,
            approvals=legacy_approvals,
        ),
    )
    assert result2.status == "done"
    assert seen == ["fake_tool"]


def test_loop_fails_on_workspace_mismatch_with_zero_model_calls(tmp_path: Path) -> None:
    repo = _git_init_repo(tmp_path)
    ws = GitWorkspace.create(repo, "run_mismatch")
    try:
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="finish", args={})],
                    usage=Usage(input_tokens=1, output_tokens=1),
                )
            ]
        )
        other_dir = tmp_path / "other"
        other_dir.mkdir()
        result = run_agent(
            make_config(),
            _WorkspaceTaskInput(workspace=str(other_dir)),
            RunContext(
                model=model,
                tools={"finish": FakeTool("finish")},
                policy=FakePolicy(),
            ),
            workspace=str(ws.worktree_path),
            git_workspace=ws,
        )
        assert result.status == "failed"
        assert "workspace_mismatch" in result.reason
        assert len(model.calls) == 0
    finally:
        ws.cleanup(force=True)


def test_loop_checks_protected_paths_on_done_blocked_and_failed(tmp_path: Path) -> None:
    repo = _git_init_repo(tmp_path)

    # 1. On done: check runs BEFORE check_runner; check_runner is never called.
    ws_done = GitWorkspace.create(repo, "run_tamper_done")
    try:
        check_called = False

        def spy_checks(checks: list[str], sandbox: Any) -> list[CheckResult]:
            nonlocal check_called
            check_called = True
            return [CheckResult(name="pytest", passed=True, output="ok")]

        def tamper_tool_fn(args: BaseModel, workspace: str) -> ToolResult:
            (Path(workspace) / "tests" / "protected" / "test_p.py").write_text("bad\n", encoding="utf-8")
            return ToolResult(ok=True, output="tampered")

        tamper_tool = FakeTool("fake_tool")
        tamper_tool.run = tamper_tool_fn  # type: ignore[method-assign]

        events: list[tuple[str, dict[str, Any]]] = []
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="fake_tool", args={})],
                    usage=Usage(input_tokens=1, output_tokens=1),
                ),
                ModelReply(
                    tool_calls=[ToolCall(id="c2", name="finish", args={"summary": "ok"})],
                    usage=Usage(input_tokens=1, output_tokens=1),
                ),
            ]
        )
        res = run_agent(
            make_config(checks=["pytest"]),
            TaskInput(),
            RunContext(
                model=model,
                tools={"fake_tool": tamper_tool, "finish": FakeTool("finish")},
                policy=FakePolicy(),
                events=lambda k, d: events.append((k, d)),
            ),
            workspace=str(ws_done.worktree_path),
            git_workspace=ws_done,
            check_runner=spy_checks,
        )
        assert res.status == "failed"
        assert "protected_path_tampered" in res.reason
        assert not check_called
        assert any(k == "error" and d.get("stage") == "protected_path_tamper" for k, d in events)
    finally:
        ws_done.cleanup(force=True)

    # 2. On blocked (ApprovalPending): protected-path check still fails run.
    ws_blk = GitWorkspace.create(repo, "run_tamper_blk")
    try:
        (ws_blk.worktree_path / "tests" / "protected" / "test_p.py").write_text("bad\n", encoding="utf-8")
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="fake_tool", args={})],
                    usage=Usage(input_tokens=1, output_tokens=1),
                )
            ]
        )
        res_blk = run_agent(
            make_config(),
            TaskInput(),
            RunContext(
                model=model,
                tools={"fake_tool": FakeTool("fake_tool"), "finish": FakeTool("finish")},
                policy=FakePolicy({"fake_tool": Decision(action="ask")}),
                approvals=ApprovalManager(),
            ),
            workspace=str(ws_blk.worktree_path),
            git_workspace=ws_blk,
        )
        assert res_blk.status == "failed"
        assert "protected_path_tampered" in res_blk.reason
    finally:
        ws_blk.cleanup(force=True)

    # 3. On failed (tool crash): protected-path check still runs and flags tamper.
    ws_fail = GitWorkspace.create(repo, "run_tamper_fail")
    try:
        (ws_fail.worktree_path / "tests" / "protected" / "test_p.py").write_text("bad\n", encoding="utf-8")
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="fake_tool", args={})],
                    usage=Usage(input_tokens=1, output_tokens=1),
                )
            ]
        )
        res_fail = run_agent(
            make_config(),
            TaskInput(),
            RunContext(
                model=model,
                tools={"fake_tool": FakeTool("fake_tool", error=RuntimeError("boom")), "finish": FakeTool("finish")},
                policy=FakePolicy(),
            ),
            workspace=str(ws_fail.worktree_path),
            git_workspace=ws_fail,
        )
        assert res_fail.status == "failed"
        assert "protected_path_tampered" in res_fail.reason
    finally:
        ws_fail.cleanup(force=True)
