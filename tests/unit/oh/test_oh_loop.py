from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.approvals import ApprovalManager
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.runner import run_agent
from backend.harness.oh.events import OhEventBridge, resolve_price_model_id
from backend.harness.oh.loop import run_agent_openhands
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.sandbox.local import LocalSandbox
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.edit import EditTool
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.read import ReadTool
from backend.harness.tools.registry import ToolRegistry
from backend.harness.tools.run import RunTool
from backend.harness.tools.search import SearchTool
from backend.harness.tools.write import WriteTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext, RunResult
from backend.schemas.sandbox import CheckResult


class _TaskInput(BaseModel):
    task_id: str = "t1"
    instruction: str = "Fix the bug"


class _PausedFakeAdapter(FakeModelAdapter):
    def __init__(self, replies: list[ModelReply], paused_per_call: float = 0.0) -> None:
        super().__init__(replies)
        self._paused_per_call = paused_per_call

    def pop_paused_seconds(self) -> float:
        return self._paused_per_call


class _FailingAdapter:
    def call(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
        model: str | None = None,
    ) -> ModelReply:
        raise RuntimeError("upstream_500")


def _make_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(WriteTool())
    reg.register(EditTool())
    reg.register(SearchTool())
    reg.register(RunTool(LocalSandbox()))
    reg.register(FinishTool())
    return reg


def _make_policy(tmp_path: Path, data: dict[str, Any] | None = None) -> PolicyEngine:
    path = tmp_path / "policy.json"
    payload = data or {
        "agent": "developer",
        "tools": {
            "read": {"allow": ["**"], "ask": [], "deny": []},
            "search": {"allow": ["**"], "ask": [], "deny": []},
            "write": {"allow": ["**"], "ask": [], "deny": []},
            "edit": {"allow": ["**"], "ask": [], "deny": []},
            "run": {"allow_commands": ["pytest"], "ask": [], "deny": []},
            "finish": {"allow": True},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return PolicyEngine(load_policy(path))


def _make_config(
    tmp_path: Path,
    *,
    limits: Limits | None = None,
    checks: list[str] | None = None,
    model: str = "cheap-coder",
) -> AgentConfig:
    prompt_file = tmp_path / "prompt.md"
    if not prompt_file.exists():
        prompt_file.write_text("You are developer.", encoding="utf-8")
    return AgentConfig(
        name="developer",
        model=model,
        prompt=str(prompt_file),
        tools=["read", "write", "edit", "search", "run", "finish"],
        permissions="policies/developer.yaml",
        limits=limits or Limits(),
        checks=checks or [],
        output_model="RunResult",
    )


def _finish_call(
    status: str = "done",
    summary: str = "completed",
    reason: str = "",
    call_id: str = "c_fin",
) -> ToolCall:
    return ToolCall(
        id=call_id,
        name="finish",
        args=RunResult(
            task_id="t1",
            status=status,  # type: ignore[arg-type]
            summary=summary,
            run_id="r1",
            reason=reason,
        ).model_dump(),
    )


def test_finishes_and_checks_pass_with_dispatcher_and_registry(tmp_path: Path) -> None:
    for use_dispatcher in (True, False):
        sub = tmp_path / ("disp" if use_dispatcher else "reg")
        ws = sub / "ws"
        ws.mkdir(parents=True)
        reg = _make_registry()
        tools_obj: Any = Dispatcher(reg) if use_dispatcher else reg
        policy = _make_policy(sub)
        cfg = _make_config(sub, checks=["pytest -q"])
        log_path = sub / "events.jsonl"
        logger = JsonlEventLogger(log_path, run_id="run_ok", project_id="p1")

        fake = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[
                        ToolCall(
                            id="c_w",
                            name="write",
                            args={"path": "out.txt", "content": "hi"},
                        )
                    ],
                    usage=Usage(input_tokens=100, output_tokens=20),
                    stop_reason="tool_calls",
                ),
                ModelReply(
                    tool_calls=[_finish_call(summary="all good")],
                    usage=Usage(input_tokens=120, output_tokens=25),
                    stop_reason="tool_calls",
                ),
            ]
        )
        res = run_agent_openhands(
            cfg,
            _TaskInput(),
            RunContext(model=fake, tools=tools_obj, policy=policy, events=logger),
            workspace=str(ws),
            check_runner=lambda checks, sb: [CheckResult(name=c, passed=True, output="ok") for c in checks],
            run_id="run_ok",
            project_id="p1",
        )
        assert res.status == "done"
        assert res.changed_files == ["out.txt"]
        assert res.tokens_used == 265
        events = read_events(log_path)
        kinds = {e.kind for e in events}
        assert EventKind.SESSION_STARTED in kinds
        assert EventKind.MODEL_CALL in kinds
        assert EventKind.TOOL_CALL in kinds
        assert EventKind.TOOL_RESULT in kinds
        assert EventKind.CHECKPOINT in kinds
        assert EventKind.DONE in kinds


def test_checks_fail_then_pass_resets_finish_succeeded(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    reg = _make_registry()
    policy = _make_policy(tmp_path)
    cfg = _make_config(tmp_path, checks=["pytest -q"])

    calls = 0

    def check_runner(checks: list[str], sb: Any) -> list[CheckResult]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [CheckResult(name="pytest -q", passed=False, output="1 failed")]
        return [CheckResult(name="pytest -q", passed=True, output="1 passed")]

    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[_finish_call(summary="first", call_id="f1")],
                usage=Usage(input_tokens=20, output_tokens=10),
                stop_reason="tool_calls",
            ),
            # Second turn: does NOT call finish, just text -> must nudge (finish_succeeded was reset!)
            ModelReply(
                text="fixing now",
                usage=Usage(input_tokens=20, output_tokens=10),
                stop_reason="stop",
            ),
            ModelReply(
                tool_calls=[_finish_call(summary="second", call_id="f2")],
                usage=Usage(input_tokens=20, output_tokens=10),
                stop_reason="tool_calls",
            ),
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=reg, policy=policy),
        workspace=str(ws),
        check_runner=check_runner,
    )
    assert res.status == "done"
    assert res.summary == "second"
    assert calls == 2


def test_checks_fail_three_times_returns_blocked(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(
        tmp_path,
        limits=Limits(max_steps=10, failed_finishes=3),
        checks=["pytest -q"],
    )
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[_finish_call(call_id=f"f{i}")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
            for i in range(3)
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
        check_runner=lambda checks, sb: [CheckResult(name="pytest -q", passed=False, output="fail")],
    )
    assert res.status == "blocked"
    assert "failed_finishes" in res.reason


def test_bad_args_finish_counts_toward_failed_finishes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(tmp_path, limits=Limits(max_steps=10, failed_finishes=2))
    # Missing required 'task_id' and 'status' -> rejected by OpenHands before executor
    bad_finish = ToolCall(id="bad_f", name="finish", args={"summary": "missing fields"})
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[bad_finish],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[bad_finish],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
    )
    assert res.status == "blocked"
    assert "failed_finishes" in res.reason


def test_agent_says_blocked_returns_blocked(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(tmp_path)
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[_finish_call(status="blocked", reason="need credentials")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
    )
    assert res.status == "blocked"
    assert "need credentials" in res.reason


def test_plain_text_finish_fallback_works(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(tmp_path, checks=["pytest -q"])
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c_w",
                        name="write",
                        args={"path": "a.py", "content": "x = 1\n"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                text="All fixed and verified.",
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="stop",
            ),
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
        check_runner=lambda checks, sb: [CheckResult(name=c, passed=True, output="ok") for c in checks],
    )
    assert res.status == "done"
    assert res.summary == "All fixed and verified."
    assert res.changed_files == ["a.py"]


def test_limits_step_token_wall_and_paused_seconds(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    reg = _make_registry()
    policy = _make_policy(tmp_path)

    # 1. Tiny step cap: 1 step + tool call -> tool executes on step 1, then stops
    #    before step 2's model call (matching runner.py).
    cfg_step = _make_config(tmp_path, limits=Limits(max_steps=1, token_cap=1000))
    fake_step = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c_w1",
                        name="write",
                        args={"path": "should_exist.txt", "content": "x"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[_finish_call(summary="unreachable")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    res_step = run_agent_openhands(
        cfg_step,
        _TaskInput(),
        RunContext(model=fake_step, tools=reg, policy=policy),
        workspace=str(ws),
    )
    assert res_step.status == "blocked"
    assert "max_steps" in res_step.reason
    assert (ws / "should_exist.txt").exists()
    assert len(fake_step.calls) == 1

    # 2. Tiny token cap + 80% budget_warning
    events_tok: list[tuple[str, dict[str, Any]]] = []
    cfg_tok = _make_config(tmp_path, limits=Limits(max_steps=10, token_cap=100))
    fake_tok = FakeModelAdapter(
        [
            ModelReply(
                text="step 1",
                usage=Usage(input_tokens=60, output_tokens=25),
                stop_reason="stop",
            ),
            ModelReply(
                text="step 2",
                usage=Usage(input_tokens=20, output_tokens=10),
                stop_reason="stop",
            ),
        ]
    )
    res_tok = run_agent_openhands(
        cfg_tok,
        _TaskInput(),
        RunContext(
            model=fake_tok,
            tools=reg,
            policy=policy,
            events=lambda k, d: events_tok.append((k, d)),
        ),
        workspace=str(ws),
    )
    assert res_tok.status == "blocked"
    assert "token_cap" in res_tok.reason
    assert any(k == "budget_warning" for k, _ in events_tok)

    # 3. pop_paused_seconds() excluded from wall_seconds
    now = [0.0]

    class _ClockPausedAdapter(FakeModelAdapter):
        def call(
            self,
            messages: list[dict[str, Any]],
            *,
            tools: list[dict[str, Any]] | None = None,
            max_tokens: int = 4096,
            model: str | None = None,
        ) -> ModelReply:
            now[0] += 25.0
            return super().call(messages, tools=tools, max_tokens=max_tokens, model=model)

        def pop_paused_seconds(self) -> float:
            return 20.0

    cfg_wall = _make_config(tmp_path, limits=Limits(max_steps=5, wall_seconds=10))
    paused_adapter = _ClockPausedAdapter(
        [
            ModelReply(
                tool_calls=[_finish_call(summary="paced ok")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ],
    )
    res_wall = run_agent_openhands(
        cfg_wall,
        _TaskInput(),
        RunContext(model=paused_adapter, tools=reg, policy=policy),
        workspace=str(ws),
        clock=lambda: now[0],
    )
    assert res_wall.status == "done"


def test_provider_rejected_reply_logged_and_nudged_and_repeated_error_stops(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    events: list[tuple[str, dict[str, Any]]] = []
    cfg = _make_config(tmp_path, limits=Limits(max_steps=10))
    fake = FakeModelAdapter(
        [
            ModelReply(
                text="[rejected: bad json]",
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_use_failed",
            ),
            ModelReply(
                tool_calls=[_finish_call(summary="recovered")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(
            model=fake,
            tools=_make_registry(),
            policy=_make_policy(tmp_path),
            events=lambda k, d: events.append((k, d)),
        ),
        workspace=str(ws),
    )
    assert res.status == "done"
    model_calls = [d for k, d in events if k == "model_call"]
    assert model_calls[0].get("rejected") is True
    assert any(k == "error" for k, _ in events)

    # 2x repeated rejected error -> blocked
    fake2 = FakeModelAdapter(
        [
            ModelReply(
                text="[rejected: x]",
                usage=Usage(input_tokens=5, output_tokens=2),
                stop_reason="tool_use_failed",
            ),
            ModelReply(
                text="[rejected: x]",
                usage=Usage(input_tokens=5, output_tokens=2),
                stop_reason="tool_use_failed",
            ),
        ]
    )
    res2 = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake2, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
    )
    assert res2.status == "blocked"
    assert "repeated_error" in res2.reason


def test_price_lookup_accepts_alias_and_model_id(tmp_path: Path) -> None:
    assert resolve_price_model_id("cheap-coder") == "openai/gpt-oss-20b"
    assert resolve_price_model_id("openai/gpt-oss-20b") == "openai/gpt-oss-20b"

    ev_alias: list[tuple[str, dict[str, Any]]] = []
    b1 = OhEventBridge(lambda k, d: ev_alias.append((k, d)), model_name="cheap-coder")
    bd1 = b1.record_model_call(Usage(input_tokens=1000, output_tokens=500), step=1)

    ev_id: list[tuple[str, dict[str, Any]]] = []
    b2 = OhEventBridge(
        lambda k, d: ev_id.append((k, d)), model_name="openai/gpt-oss-20b"
    )
    bd2 = b2.record_model_call(Usage(input_tokens=1000, output_tokens=500), step=1)

    assert bd1 is not None and bd2 is not None
    assert bd1.cost_usd == bd2.cost_usd > 0
    assert bd1.cost_inr == bd2.cost_inr > 0


def test_model_error_returns_failed_and_approval_pending_returns_blocked(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(tmp_path)
    res_err = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(
            model=_FailingAdapter(),  # type: ignore[arg-type]
            tools=_make_registry(),
            policy=_make_policy(tmp_path),
        ),
        workspace=str(ws),
    )
    assert res_err.status == "failed"
    assert "upstream_500" in res_err.reason

    policy_ask = _make_policy(
        tmp_path,
        {
            "agent": "developer",
            "tools": {"write": {"allow": [], "ask": ["**"], "deny": []}},
        },
    )
    approvals = ApprovalManager(audit_path=tmp_path / "audit.jsonl")
    fake_ask = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c_w",
                        name="write",
                        args={"path": "x.txt", "content": "y"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ]
    )
    res_ask = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(
            model=fake_ask,
            tools=_make_registry(),
            policy=policy_ask,
            approvals=approvals,
        ),
        workspace=str(ws),
    )
    assert res_ask.status == "blocked"
    assert "waiting_for_approval" in res_ask.reason


def test_run_agent_dispatches_per_harness_yaml(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "harness.yaml").write_text("loop: openhands\n", encoding="utf-8")

    events: list[tuple[str, dict[str, Any]]] = []
    cfg = _make_config(tmp_path)
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[_finish_call(summary="dispatched")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ]
    )
    res = run_agent(
        cfg,
        _TaskInput(),
        RunContext(
            model=fake,
            tools=_make_registry(),
            policy=_make_policy(tmp_path),
            events=lambda k, d: events.append((k, d)),
        ),
        workspace=str(ws),
    )
    assert res.status == "done"
    assert res.summary == "dispatched"
    started = next(d for k, d in events if k == "session_started")
    assert started.get("loop") == "openhands"


def test_token_cap_runs_current_reply_tools_then_stops_before_next_call(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(tmp_path, limits=Limits(max_steps=10, token_cap=50))
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c_w",
                        name="write",
                        args={"path": "created_at_cap.txt", "content": "ok"},
                    )
                ],
                usage=Usage(input_tokens=40, output_tokens=20),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[_finish_call(summary="unreachable")],
                usage=Usage(input_tokens=5, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
    )
    assert res.status == "blocked"
    assert "token_cap" in res.reason
    assert (ws / "created_at_cap.txt").read_text(encoding="utf-8") == "ok"
    assert len(fake.calls) == 1


def test_no_tool_call_records_repeated_error_after_more_than_two_nudges(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(tmp_path, limits=Limits(max_steps=10, token_cap=5000))
    fake = FakeModelAdapter(
        [
            ModelReply(text="just thinking 1", usage=Usage(input_tokens=5, output_tokens=5), stop_reason="stop"),
            ModelReply(text="just thinking 2", usage=Usage(input_tokens=5, output_tokens=5), stop_reason="stop"),
            ModelReply(text="just thinking 3", usage=Usage(input_tokens=5, output_tokens=5), stop_reason="stop"),
            ModelReply(text="just thinking 4", usage=Usage(input_tokens=5, output_tokens=5), stop_reason="stop"),
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
    )
    assert res.status == "blocked"
    assert "repeated_error" in res.reason
    assert "No tool call after 2 nudges" in res.reason
    assert len(fake.calls) == 4


def test_changed_files_ignores_finish_args_uses_adapter_state(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config(tmp_path)
    fake = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c_w",
                        name="write",
                        args={"path": "real.txt", "content": "hi"},
                    ),
                    ToolCall(
                        id="c_fin",
                        name="finish",
                        args={
                            "run_id": "run_test",
                            "task_id": "task_test",
                            "status": "done",
                            "summary": "done",
                            "changed_files": ["fake_from_finish_args.py"],
                        },
                    ),
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ]
    )
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
    )
    assert res.status == "done"
    assert res.changed_files == ["real.txt"]


def test_protected_path_tampering_checked_before_checks_and_git_error_fails(
    tmp_path: Path,
) -> None:
    from backend.harness.sandbox.git_workspace import GitWorkspaceError

    ws = tmp_path / "ws"
    ws.mkdir()

    class _TamperedGitWorkspace:
        branch = "main"

        def __init__(self, worktree_path: Path) -> None:
            self.worktree_path = worktree_path
            self.restored: list[str] = []
            self._tampered: list[str] = ["tests/test_eval.py"]

        def touched_protected_paths(self, protected: tuple[str, ...]) -> list[str]:
            return list(self._tampered)

        def restore_protected(self, protected: tuple[str, ...]) -> list[str]:
            restored = list(self._tampered)
            self.restored.extend(restored)
            self._tampered.clear()
            return restored

        def diff(self) -> Any:
            return type("Diff", (), {"changed_files": []})()

    check_called = False

    def _check_runner(checks: list[str], sandbox: Any) -> list[CheckResult]:
        nonlocal check_called
        check_called = True
        return [CheckResult(command=c, passed=True, output="ok") for c in checks]

    cfg = _make_config(tmp_path, checks=["pytest"])
    fake1 = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[_finish_call(summary="tampered")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ]
    )
    git_ws1 = _TamperedGitWorkspace(ws)
    res1 = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake1, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
        check_runner=_check_runner,
        git_workspace=git_ws1,  # type: ignore[arg-type]
    )
    assert res1.status == "failed"
    assert "protected_path_modified" in res1.reason
    assert git_ws1.restored == ["tests/test_eval.py"]
    assert check_called is False

    class _ErrorGitWorkspace:
        branch = "main"

        def __init__(self, worktree_path: Path) -> None:
            self.worktree_path = worktree_path

        def touched_protected_paths(self, protected: tuple[str, ...]) -> list[str]:
            raise GitWorkspaceError("git status broken")

        def diff(self) -> Any:
            raise GitWorkspaceError("git diff broken")

    fake2 = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[_finish_call(summary="ok")],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            )
        ]
    )
    res2 = run_agent_openhands(
        _make_config(tmp_path),
        _TaskInput(),
        RunContext(model=fake2, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
        git_workspace=_ErrorGitWorkspace(ws),  # type: ignore[arg-type]
    )
    assert res2.status == "failed"
    assert "git_workspace_diff_failed" in res2.reason


def test_no_progress_threshold_warns_only_and_allows_finish(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "loop.txt").write_text("same content\n", encoding="utf-8")
    cfg = _make_config(tmp_path, limits=Limits(max_steps=30, token_cap=50000))

    def _read_reply(i: int) -> ModelReply:
        return ModelReply(
            tool_calls=[ToolCall(id=f"c_r{i}", name="read", args={"path": "loop.txt"})],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        )

    replies = [_read_reply(i) for i in range(1, 7)]
    replies.append(
        ModelReply(
            tool_calls=[_finish_call(summary="recovered after warnings")],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        )
    )
    fake = FakeModelAdapter(replies)
    res = run_agent_openhands(
        cfg,
        _TaskInput(),
        RunContext(model=fake, tools=_make_registry(), policy=_make_policy(tmp_path)),
        workspace=str(ws),
        no_progress_threshold=2,
    )
    assert res.status == "done"
    assert res.summary == "recovered after warnings"
    assert len(fake.calls) == 7
    # Calls 4, 5, 6, 7 (indices 3..6) must have received warnings for counts 3..6
    for idx, expected_count in [(3, 3), (4, 4), (5, 5), (6, 6)]:
        assert any(
            f"No progress detected: 'read' repeated the same result {expected_count} times"
            in str(m.get("content", ""))
            for m in fake.calls[idx].messages
        )
