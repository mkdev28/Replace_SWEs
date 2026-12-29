"""OpenHands-backed run_agent implementation with logs, limits, and isolation (M49)."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from backend.harness.approvals import ApprovalManager, ApprovalPending
from backend.harness.config import ConfigError, _parse_config_file
from backend.harness.loop.limits import check_limits, remaining_max_tokens
from backend.harness.loop.state import LoopState
from backend.harness.oh.events import OhEventBridge
from backend.harness.oh.tools import (
    AdapterState,
    agent_tool_kwargs,
    build_openhands_tools,
    ensure_isolated_home,
)
from backend.harness.sandbox.docker_sandbox import DEFAULT_PROTECTED_PATHS
from backend.harness.sandbox.git_workspace import GitWorkspace, GitWorkspaceError
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.registry import ToolRegistry
from backend.schemas.config import AgentConfig
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall
from backend.schemas.run import RunContext, RunResult
from backend.schemas.sandbox import CheckResult, Sandbox
from backend.schemas.tool import ToolResult

CheckRunner = Callable[[list[str], Sandbox | None], list[CheckResult]]

NUDGE_MESSAGE = (
    "No tool call received. Respond with a structured tool call from the available tools. "
    "Call `finish` to complete the task (plain text fallback is only accepted when "
    "stop_reason is 'stop', at least one file changed, and all configured checks pass)."
)


def load_harness_loop_mode(path: Path = Path("configs/harness.yaml")) -> str:
    """Read `loop` mode ('ours' or 'openhands') from configs/harness.yaml."""
    if not path.exists():
        return "ours"
    try:
        data = _parse_config_file(path)
    except ConfigError:
        return "ours"
    mode = str(data.get("loop", "ours")).strip().lower()
    return mode if mode in {"ours", "openhands"} else "ours"


def _resolve_registry(tools_obj: Any, output_model: type[BaseModel]) -> ToolRegistry:
    """Accept either a ToolRegistry or a Dispatcher as ctx.tools."""
    if isinstance(tools_obj, ToolRegistry):
        src = tools_obj
    elif isinstance(tools_obj, Dispatcher):
        src = tools_obj._registry
    else:
        raise TypeError(
            f"ctx.tools must be ToolRegistry or Dispatcher, got {type(tools_obj).__name__}"
        )

    reg = ToolRegistry()
    for tool in src.list_tools():
        if tool.name == "finish" and getattr(tool, "input_model", None) is not output_model:
            reg.register(FinishTool(output_model=output_model))
        else:
            reg.register(tool)
    return reg


def _resolve_output_model(
    config: AgentConfig,
    output_models: dict[str, type[BaseModel]] | None,
) -> type[BaseModel]:
    if output_models and config.output_model in output_models:
        return output_models[config.output_model]
    return RunResult


def _format_task_message(config: AgentConfig, inputs: BaseModel) -> str:
    data = inputs.model_dump()
    if "instruction" in data:
        task_id = data.get("task_id", "")
        header = (
            f"Task (id: {task_id}): {data['instruction']}"
            if task_id
            else f"Task: {data['instruction']}"
        )
    else:
        header = f"Task: {json.dumps(data)}"
    checks = ", ".join(config.checks) if config.checks else "none"
    limits = config.limits
    return (
        f"{header}\n"
        f"Checks on finish: {checks}\n"
        f"Limits: max_steps={limits.max_steps}, token_cap={limits.token_cap}, "
        f"wall_seconds={limits.wall_seconds}\n"
        "Protocol: act using structured tool calls. `finish` is the normal and preferred "
        "way to complete the task; plain text fallback is accepted only when "
        "stop_reason=='stop', at least one file has changed, and all configured checks pass. "
        "Provider-rejected responses and error messages never complete a run."
    )


def _load_system_prompt(config: AgentConfig) -> str:
    prompt_path = Path(config.prompt)
    if prompt_path.is_file():
        text = prompt_path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return f"Agent: {config.name}"


def _run_configured_checks(
    config: AgentConfig,
    ctx: RunContext,
    check_runner: CheckRunner | None,
) -> tuple[bool, str]:
    if not config.checks:
        return True, ""
    if check_runner is None:
        return False, "Checks configured but no check_runner was provided."
    results = check_runner(config.checks, ctx.sandbox)
    failed = [r for r in results if not r.passed]
    if not failed:
        return True, ""
    lines = [f"- {r.name}: {r.output or 'failed'}" for r in failed]
    return False, "Checks failed:\n" + "\n".join(lines)


def _finalize_result(
    result: RunResult,
    *,
    state: LoopState,
    adapter_state: AdapterState,
    git_workspace: GitWorkspace | None,
    protected_paths: tuple[str, ...],
    bridge: OhEventBridge,
) -> RunResult:
    if git_workspace is None:
        if not result.changed_files and adapter_state.changed_files:
            return result.model_copy(
                update={"changed_files": list(adapter_state.changed_files)}
            )
        return result

    changed_files = list(result.changed_files)
    tampered_protected: list[str] = []
    try:
        tampered_protected = git_workspace.touched_protected_paths(protected_paths)
        diff = git_workspace.diff()
        changed_files = [p for p in diff.changed_files if p not in tampered_protected]
    except GitWorkspaceError as exc:
        err_msg = f"git_workspace_diff_failed: {exc}"
        bridge.emit(
            EventKind.ERROR,
            {"step": state.steps, "error": err_msg},
            step=state.steps,
        )
        return result.model_copy(
            update={
                "status": "failed",
                "reason": err_msg,
                "changed_files": changed_files,
            }
        )

    if tampered_protected:
        try:
            git_workspace.restore_protected(protected_paths)
        except GitWorkspaceError as exc:
            bridge.emit(
                EventKind.ERROR,
                {"step": state.steps, "error": f"protected_restore_failed: {exc}"},
                step=state.steps,
            )
        reason = "protected_path_modified: " + ", ".join(tampered_protected)
        bridge.emit(
            EventKind.ERROR,
            {"step": state.steps, "error": reason},
            step=state.steps,
        )
        return result.model_copy(
            update={
                "status": "failed",
                "reason": reason,
                "branch": git_workspace.branch,
                "changed_files": changed_files,
            }
        )

    return result.model_copy(
        update={
            "branch": git_workspace.branch,
            "changed_files": changed_files,
        }
    )


def _request_approval(
    approvals: Any,
    call: ToolCall,
    *,
    run_id: str,
    agent: str,
    reason: str,
    project_id: str,
    step: int,
) -> ToolResult:
    if approvals is None:
        return ToolResult(
            ok=False,
            output=f"Tool '{call.name}' requires approval, but no approval handler is configured.",
        )
    if isinstance(approvals, ApprovalManager):
        return approvals.request(
            call,
            run_id=run_id,
            agent=agent,
            reason=reason,
            project_id=project_id,
            step=step,
        )
    if callable(approvals):
        return approvals(call)
    return approvals.request(call)


def run_agent_openhands(
    config: AgentConfig,
    inputs: BaseModel,
    ctx: RunContext,
    *,
    workspace: str = ".",
    check_runner: CheckRunner | None = None,
    output_models: dict[str, type[BaseModel]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    max_tokens: int = 4096,
    min_call_tokens: int = 16,
    no_progress_threshold: int = 2,
    run_id: str | None = None,
    git_workspace: GitWorkspace | None = None,
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS,
    project_id: str = "",
) -> RunResult:
    """Execute the bounded agent loop on OpenHands SDK with RunResult parity."""
    ensure_isolated_home()

    from openhands.sdk import Agent, AgentContext, Conversation
    from openhands.sdk.conversation.exceptions import ConversationRunError

    from backend.harness.oh.llm import (
        HarnessLLM,
        LimitReachedError,
        ProviderRejectedReplyError,
        is_rejected_reply,
    )

    resolved_run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
    task_id = str(getattr(inputs, "task_id", ""))
    loop_state = LoopState(
        run_id=resolved_run_id,
        task_id=task_id,
        started_at=clock(),
    )
    bridge = OhEventBridge(
        ctx.events,
        model_name=config.model,
        token_cap=config.limits.token_cap,
    )

    if git_workspace is not None:
        wt_resolved = git_workspace.worktree_path.resolve()
        ws_resolved = Path(workspace).resolve()
        if ws_resolved != wt_resolved:
            return RunResult(
                task_id=task_id,
                status="failed",
                branch=git_workspace.branch,
                tokens_used=0,
                run_id=resolved_run_id,
                reason=f"workspace_mismatch: workspace '{ws_resolved}' != worktree '{wt_resolved}'",
            )
        input_ws = getattr(inputs, "workspace", None)
        if isinstance(input_ws, str) and input_ws.strip():
            in_ws_resolved = Path(input_ws).resolve()
            if in_ws_resolved != wt_resolved:
                return RunResult(
                    task_id=task_id,
                    status="failed",
                    branch=git_workspace.branch,
                    tokens_used=0,
                    run_id=resolved_run_id,
                    reason=(
                        f"workspace_mismatch: inputs.workspace '{in_ws_resolved}' "
                        f"!= worktree '{wt_resolved}'"
                    ),
                )
        if isinstance(ctx.approvals, ApprovalManager):
            try:
                ctx.approvals.validate_audit_path(wt_resolved)
            except ValueError as exc:
                return RunResult(
                    task_id=task_id,
                    status="failed",
                    branch=git_workspace.branch,
                    tokens_used=0,
                    run_id=resolved_run_id,
                    reason=f"audit_path_inside_workspace: {exc}",
                )

    output_model = _resolve_output_model(config, output_models)
    registry = _resolve_registry(ctx.tools, output_model)

    bridge.emit(
        EventKind.SESSION_STARTED,
        {
            "step": 0,
            "agent": config.name,
            "model": config.model,
            "tools": config.tools,
            "loop": "openhands",
        },
        step=0,
    )

    no_progress_warnings: list[str] = []
    no_progress_max_count = 0
    no_progress_last_tool = ""
    conv_ref: dict[str, Any] = {}

    def _emit_with_no_progress(kind: Any, data: dict[str, Any]) -> None:
        nonlocal no_progress_max_count, no_progress_last_tool
        bridge.emit(kind, data)
        kind_val = getattr(kind, "value", str(kind))
        if (
            kind_val == "tool_result"
            and data.get("call") != "finish"
            and adapter_state.approval_pending is None
            and not stopped_by_harness
        ):
            tname = str(data.get("call", ""))
            sig = json.dumps(
                {
                    "name": tname,
                    "args": data.get("args", {}),
                    "ok": bool(data.get("ok")),
                    "output": data.get("output", ""),
                },
                sort_keys=True,
            )
            count = loop_state.record_call_result(sig)
            if count > no_progress_threshold:
                no_progress_warnings.append(
                    f"No progress detected: '{tname}' repeated the same "
                    f"result {count} times. Try something else."
                )
                if count > no_progress_max_count:
                    no_progress_max_count = count
                    no_progress_last_tool = tname
                conv = conv_ref.get("conv")
                if conv is not None:
                    conv.pause()

    oh_tools, adapter_state = build_openhands_tools(
        registry,
        workspace=workspace,
        agent_name=config.name,
        policy=ctx.policy,
        tool_names=config.tools,
        approvals=ctx.approvals,
        events=_emit_with_no_progress,
        run_id=resolved_run_id,
        project_id=project_id,
    )

    stopped_by_harness = False
    stop_reason: str | None = None
    limit_emitted = False
    last_reply: ModelReply | None = None

    def _is_turn_end_limit(reason: str) -> bool:
        return reason.startswith(("max_steps", "token_cap"))

    def _trigger_limit(reason: str) -> None:
        nonlocal stopped_by_harness, stop_reason, limit_emitted
        stopped_by_harness = True
        stop_reason = reason
        adapter_state.stopped_reason = reason
        if not limit_emitted:
            limit_emitted = True
            bridge.emit(
                EventKind.LIMIT,
                {"step": loop_state.steps, "reason": reason},
                step=loop_state.steps,
            )
        conv = conv_ref.get("conv")
        if conv is not None:
            conv.pause()

    def _before_model_call() -> None:
        nonlocal stopped_by_harness, stop_reason, limit_emitted
        limit_reason = check_limits(loop_state, config.limits, clock())
        if limit_reason is None:
            effective = remaining_max_tokens(
                loop_state,
                config.limits,
                max_tokens,
                min_call_tokens=min_call_tokens,
            )
            if effective is None:
                limit_reason = (
                    f"token_cap budget too small for a useful call "
                    f"({config.limits.token_cap - loop_state.total_tokens} remaining)"
                )
        if limit_reason is not None:
            stopped_by_harness = True
            stop_reason = limit_reason
            if not limit_emitted:
                limit_emitted = True
                bridge.emit(
                    EventKind.LIMIT,
                    {"step": loop_state.steps, "reason": limit_reason},
                    step=loop_state.steps,
                )
            raise LimitReachedError(limit_reason)

    def _on_reply(reply: ModelReply, paused_s: float) -> None:
        nonlocal last_reply
        loop_state.paused_seconds += paused_s
        loop_state.steps += 1
        adapter_state.step = loop_state.steps
        loop_state.record_usage(reply.usage)
        rejected = is_rejected_reply(reply)
        bridge.record_model_call(
            reply.usage,
            step=loop_state.steps,
            text=reply.text,
            stop_reason=reply.stop_reason,
            tool_calls=reply.tool_calls,
            rejected=rejected,
        )
        if rejected:
            reason = f"Provider rejected response ({reply.stop_reason or 'rejected'})"
            bridge.emit(
                EventKind.ERROR,
                {"step": loop_state.steps, "error": reason},
                step=loop_state.steps,
            )
            loop_state.nudges += 1
            loop_state.consecutive_nudges += 1
            loop_state.record_error(reason)
        else:
            last_reply = reply
            if reply.tool_calls:
                loop_state.consecutive_nudges = 0

        limit_reason = check_limits(loop_state, config.limits, clock())
        if limit_reason is not None and not _is_turn_end_limit(limit_reason):
            _trigger_limit(limit_reason)

    def _on_oh_event(event: Any) -> None:
        etype = type(event).__name__
        if etype == "AgentErrorEvent":
            err_msg = str(getattr(event, "error", "agent_error"))
            tname = getattr(event, "tool_name", None)
            if tname == "finish":
                loop_state.failed_finishes += 1
                loop_state.record_error(f"finish: {err_msg}")
            else:
                loop_state.record_error(err_msg)
            bridge.emit(
                EventKind.ERROR,
                {"step": loop_state.steps, "error": err_msg, "tool": tname},
                step=loop_state.steps,
            )
        elif etype == "ObservationEvent":
            obs = getattr(event, "observation", None)
            if (
                obs is not None
                and getattr(obs, "is_error", False)
                and adapter_state.approval_pending is None
                and not stopped_by_harness
            ):
                loop_state.record_error(getattr(obs, "text", "tool_error"))
            elif (
                obs is not None
                and not getattr(obs, "is_error", False)
                and not no_progress_warnings
            ):
                loop_state.consecutive_same_error = 0
                loop_state.last_error = ""

        limit_reason = check_limits(loop_state, config.limits, clock())
        if limit_reason is not None and not _is_turn_end_limit(limit_reason):
            _trigger_limit(limit_reason)

    def _blocked(reason: str) -> RunResult:
        bridge.emit(
            EventKind.DONE,
            {"step": loop_state.steps, "status": "blocked", "reason": reason},
            step=loop_state.steps,
        )
        return _finalize_result(
            RunResult(
                task_id=task_id,
                status="blocked",
                changed_files=list(adapter_state.changed_files),
                summary="",
                tokens_used=loop_state.total_tokens,
                run_id=resolved_run_id,
                reason=reason,
            ),
            state=loop_state,
            adapter_state=adapter_state,
            git_workspace=git_workspace,
            protected_paths=protected_paths,
            bridge=bridge,
        )

    def _failed(reason: str) -> RunResult:
        bridge.emit(
            EventKind.ERROR,
            {"step": loop_state.steps, "error": reason},
            step=loop_state.steps,
        )
        bridge.emit(
            EventKind.DONE,
            {"step": loop_state.steps, "status": "failed", "reason": reason},
            step=loop_state.steps,
        )
        return _finalize_result(
            RunResult(
                task_id=task_id,
                status="failed",
                changed_files=list(adapter_state.changed_files),
                summary="",
                tokens_used=loop_state.total_tokens,
                run_id=resolved_run_id,
                reason=reason,
            ),
            state=loop_state,
            adapter_state=adapter_state,
            git_workspace=git_workspace,
            protected_paths=protected_paths,
            bridge=bridge,
        )

    def _done(
        summary: str,
        changed_files: list[str] | None = None,
        *,
        completed_by: str = "finish",
    ) -> RunResult:
        files = (
            list(changed_files)
            if changed_files is not None
            else list(adapter_state.changed_files)
        )
        bridge.emit(
            EventKind.CHECKPOINT,
            {
                "stage": "completion",
                "completed_by": completed_by,
                "step": loop_state.steps,
                "changed_files": files,
                "tokens_used": loop_state.total_tokens,
            },
            step=loop_state.steps,
        )
        raw = RunResult(
            task_id=task_id,
            status="done",
            changed_files=files,
            summary=summary,
            tokens_used=loop_state.total_tokens,
            run_id=resolved_run_id,
        )
        finalized = _finalize_result(
            raw,
            state=loop_state,
            adapter_state=adapter_state,
            git_workspace=git_workspace,
            protected_paths=protected_paths,
            bridge=bridge,
        )
        bridge.emit(
            EventKind.DONE,
            {
                "step": loop_state.steps,
                "status": finalized.status,
                "reason": finalized.reason,
            },
            step=loop_state.steps,
        )
        return finalized

    harness_llm = HarnessLLM(
        adapter=ctx.model,
        model_name=config.model,
        max_tokens=max_tokens,
        max_tokens_fn=lambda: remaining_max_tokens(
            loop_state,
            config.limits,
            max_tokens,
            min_call_tokens=min_call_tokens,
        ),
        on_reply=_on_reply,
        before_call=_before_model_call,
    )
    agent = Agent(
        llm=harness_llm,
        tools=oh_tools,
        system_prompt=_load_system_prompt(config),
        agent_context=AgentContext(
            load_user_skills=False,
            load_public_skills=False,
            load_project_skills=False,
            load_memory=False,
        ),
        **agent_tool_kwargs(),
    )

    conv_ws = Path(tempfile.mkdtemp(prefix="oh_loop_ws_"))
    conv = Conversation(
        agent=agent,
        workspace=str(conv_ws),
        callbacks=[_on_oh_event],
        max_iteration_per_run=max(1, config.limits.max_steps),
        stuck_detection=False,
        visualizer=None,
    )
    conv_ref["conv"] = conv

    try:
        conv.send_message(_format_task_message(config, inputs))

        while True:
            limit_reason = check_limits(loop_state, config.limits, clock())
            if limit_reason is not None:
                if not limit_emitted:
                    limit_emitted = True
                    bridge.emit(
                        EventKind.LIMIT,
                        {"step": loop_state.steps, "reason": limit_reason},
                        step=loop_state.steps,
                    )
                return _blocked(limit_reason)

            # Reset finish state before every run so an earlier success is never reused.
            adapter_state.finish_succeeded = False
            adapter_state.finish_output = None
            adapter_state.finish_error = None
            adapter_state.step = loop_state.steps
            last_reply = None

            remaining_steps = max(1, config.limits.max_steps - loop_state.steps)
            conv.max_iteration_per_run = remaining_steps

            try:
                conv.run()
            except ConversationRunError as exc:
                cause = exc.__cause__
                if isinstance(cause, LimitReachedError):
                    return _blocked(cause.reason)
                if isinstance(cause, ProviderRejectedReplyError):
                    post_limit = check_limits(loop_state, config.limits, clock())
                    if post_limit is not None:
                        if not limit_emitted:
                            limit_emitted = True
                            bridge.emit(
                                EventKind.LIMIT,
                                {"step": loop_state.steps, "reason": post_limit},
                                step=loop_state.steps,
                            )
                        return _blocked(post_limit)
                    conv.send_message(NUDGE_MESSAGE)
                    continue
                return _failed(f"Model/conversation error: {cause or exc}")
            except Exception as exc:  # noqa: BLE001
                return _failed(f"Model/conversation error: {exc}")

            if stopped_by_harness and stop_reason is not None:
                return _blocked(stop_reason)

            if adapter_state.approval_pending is not None:
                return _blocked(
                    f"waiting_for_approval: {adapter_state.approval_pending.request_id}"
                )

            if no_progress_warnings and not adapter_state.finish_succeeded:
                warning_text = "\n".join(no_progress_warnings)
                no_progress_warnings.clear()
                if no_progress_max_count > no_progress_threshold + 1:
                    loop_state.record_error(f"no_progress: {no_progress_last_tool}")
                no_progress_max_count = 0
                post_limit = check_limits(loop_state, config.limits, clock())
                if post_limit is not None:
                    if not limit_emitted:
                        limit_emitted = True
                        bridge.emit(
                            EventKind.LIMIT,
                            {"step": loop_state.steps, "reason": post_limit},
                            step=loop_state.steps,
                        )
                    return _blocked(post_limit)
                conv.send_message(warning_text)
                continue

            def _check_protected_before_checks() -> RunResult | None:
                if git_workspace is None:
                    return None
                try:
                    tampered = git_workspace.touched_protected_paths(protected_paths)
                except GitWorkspaceError as exc:
                    return _failed(f"git_workspace_diff_failed: {exc}")
                if tampered:
                    try:
                        git_workspace.restore_protected(protected_paths)
                    except GitWorkspaceError:
                        pass
                    msg = f"protected_path_modified: {', '.join(tampered)}"
                    bridge.emit(
                        EventKind.ERROR,
                        {
                            "step": loop_state.steps,
                            "error": msg,
                            "protected_paths": tampered,
                        },
                        step=loop_state.steps,
                    )
                    return _failed(msg)
                return None

            if adapter_state.finish_succeeded:
                raw_out = adapter_state.finish_output or {}
                try:
                    validated = output_model.model_validate(raw_out)
                except ValidationError as exc:
                    loop_state.failed_finishes += 1
                    loop_state.record_error(f"finish: {exc}")
                    post_limit = check_limits(loop_state, config.limits, clock())
                    if post_limit is not None:
                        if not limit_emitted:
                            limit_emitted = True
                            bridge.emit(
                                EventKind.LIMIT,
                                {"step": loop_state.steps, "reason": post_limit},
                                step=loop_state.steps,
                            )
                        return _blocked(post_limit)
                    conv.send_message(f"Invalid finish output: {exc}")
                    continue

                out_data = validated.model_dump()
                out_status = out_data.get("status", "done")
                out_summary = str(out_data.get("summary", ""))
                out_reason = str(out_data.get("reason", ""))

                if out_status == "blocked":
                    return _blocked(out_reason or out_summary or "Agent blocked")

                tamper_result = _check_protected_before_checks()
                if tamper_result is not None:
                    return tamper_result

                checks_ok, check_msg = _run_configured_checks(config, ctx, check_runner)
                if checks_ok:
                    return _done(out_summary)

                loop_state.failed_finishes += 1
                loop_state.record_error(check_msg)
                post_limit = check_limits(loop_state, config.limits, clock())
                if post_limit is not None:
                    if not limit_emitted:
                        limit_emitted = True
                        bridge.emit(
                            EventKind.LIMIT,
                            {"step": loop_state.steps, "reason": post_limit},
                            step=loop_state.steps,
                        )
                    return _blocked(post_limit)
                conv.send_message(
                    f"Finish rejected because checks failed:\n{check_msg}\nFix the issues and call `finish` again."
                )
                continue

            # Plain-text finish fallback (matching runner.py)
            if (
                last_reply is not None
                and not is_rejected_reply(last_reply)
                and last_reply.stop_reason == "stop"
                and (last_reply.text or "").strip()
                and adapter_state.changed_files
                and config.checks
                and check_runner is not None
            ):
                loop_state.consecutive_nudges = 0
                trimmed = last_reply.text.strip()
                synthetic = ToolCall(
                    id=f"plain_finish_{loop_state.steps}",
                    name="finish",
                    args={"summary": trimmed},
                )
                decision = ctx.policy.check(config.name, synthetic)
                if decision.action == "deny":
                    reason = decision.reason or "Denied by policy."
                    loop_state.failed_finishes += 1
                    loop_state.record_error(f"finish: {reason}")
                    conv.send_message(f"finish denied: {reason}")
                    continue
                if decision.action == "ask":
                    try:
                        approval = _request_approval(
                            ctx.approvals,
                            synthetic,
                            run_id=resolved_run_id,
                            agent=config.name,
                            reason=decision.reason,
                            project_id=project_id,
                            step=loop_state.steps,
                        )
                    except ApprovalPending as exc:
                        return _blocked(f"waiting_for_approval: {exc.request.request_id}")
                    if not approval.ok:
                        loop_state.failed_finishes += 1
                        loop_state.record_error(f"finish: {approval.output}")
                        conv.send_message(f"finish denied: {approval.output}")
                        continue
                tamper_result = _check_protected_before_checks()
                if tamper_result is not None:
                    return tamper_result
                checks_ok, check_msg = _run_configured_checks(config, ctx, check_runner)
                if checks_ok:
                    return _done(trimmed, completed_by="text_fallback")
                loop_state.failed_finishes += 1
                loop_state.record_error(check_msg)
                conv.send_message(f"Checks failed:\n{check_msg}\n{NUDGE_MESSAGE}")
                continue

            # No finish called -> nudge and continue
            loop_state.nudges += 1
            loop_state.consecutive_nudges += 1
            if loop_state.consecutive_nudges > 2:
                loop_state.record_error("No tool call after 2 nudges")
            post_limit = check_limits(loop_state, config.limits, clock())
            if post_limit is not None:
                if not limit_emitted:
                    limit_emitted = True
                    bridge.emit(
                        EventKind.LIMIT,
                        {"step": loop_state.steps, "reason": post_limit},
                        step=loop_state.steps,
                    )
                return _blocked(post_limit)
            conv.send_message(NUDGE_MESSAGE)
    finally:
        conv.close()
        shutil.rmtree(conv_ws, ignore_errors=True)
