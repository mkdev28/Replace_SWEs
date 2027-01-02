import hashlib
import json
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from backend.harness.adapters.openai_compat import (
    ContextTooLongError,
    MalformedToolCallError,
    RateLimitError,
    ServerError,
)
from backend.harness.approvals import ApprovalManager, ApprovalPending
from backend.harness.context.compaction import CompactionConfig, compact_history
from backend.harness.context.trim import trim_output, trim_tool_history
from backend.harness.loop.limits import (
    check_budget_warning,
    check_limits,
    remaining_max_tokens,
)
from backend.harness.loop.pacing import OversizedCallError
from backend.harness.loop.state import LoopState
from backend.harness.sandbox.docker_sandbox import DEFAULT_PROTECTED_PATHS
from backend.harness.sandbox.git_workspace import GitWorkspace, GitWorkspaceError
from backend.harness.sandbox.local import SandboxCrashedError
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.registry import ToolRegistry
from backend.harness.usage import CostMeter, PriceTable
from backend.schemas.config import AgentConfig
from backend.schemas.model import ModelReply, ToolCall
from backend.schemas.run import RunContext, RunResult
from backend.schemas.sandbox import CheckResult, Sandbox
from backend.schemas.tool import Tool, ToolResult

CheckRunner = Callable[[list[str], Sandbox | None], list[CheckResult]]

NUDGE_MESSAGE = (
    "No tool call received. Respond with a structured tool call from the available tools. "
    "Call `finish` to complete the task (plain text fallback is only accepted when "
    "stop_reason is 'stop', at least one file changed, and all configured checks pass)."
)

_REJECTED_STOP_REASONS = frozenset(
    {"tool_use_failed", "output_parse_failed", "failed_generation"}
)


def _is_rejected_reply(reply: ModelReply) -> bool:
    """Return True when a ModelReply represents a provider-rejected generation."""
    if reply.stop_reason in _REJECTED_STOP_REASONS:
        return True
    return (reply.text or "").lstrip().startswith("[rejected:")


def _format_task_message(config: AgentConfig, inputs: BaseModel) -> str:
    """Build a compact, deterministic task envelope sent once at step 0."""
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


_SECRET_KEY_PARTS = ("api_key", "token", "secret", "password", "authorization")
_MAX_LOGGED_OUTPUT_CHARS = 100_000


def _sanitize_tool_args(args: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in args.items():
        lower_key = str(key).lower()
        if any(part in lower_key for part in _SECRET_KEY_PARTS):
            sanitized[key] = "***"
        elif isinstance(value, str):
            sanitized[key] = trim_output(value, head_chars=200, tail_chars=200)
        else:
            sanitized[key] = value
    return sanitized


def _load_system_prompt(config: AgentConfig) -> str:
    prompt_path = Path(config.prompt)
    if prompt_path.is_file():
        text = prompt_path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return f"Agent: {config.name}"


def _state_snapshot(state: LoopState, now_s: float) -> dict[str, Any]:
    return {
        "steps": state.steps,
        "total_tokens": state.total_tokens,
        "input_tokens": state.input_tokens,
        "output_tokens": state.output_tokens,
        "elapsed_s": max(0.0, now_s - state.started_at - state.paused_seconds),
        "paused_seconds": state.paused_seconds,
        "nudges": state.nudges,
        "consecutive_nudges": state.consecutive_nudges,
        "failed_finishes": state.failed_finishes,
        "consecutive_same_error": state.consecutive_same_error,
        "last_error": state.last_error,
        "call_result_counts": dict(state.call_result_counts),
        "consecutive_no_progress": state.consecutive_no_progress,
        "total_cost_usd": state.total_cost_usd,
        "budget_warned": state.budget_warned,
    }


def _build_tool_signature(call: Any, result: Any) -> str:
    """Build a normalized signature for repeated-operation detection.

    For `read`, hashes normalized returned content (excluding metadata) together with
    normalized path and `line_start` so distinct line ranges stay distinct while
    minor `line_end` tweaks on identical unchanged content still match.
    """
    if call.name == "read":
        raw_path = str(call.args.get("path") or "").strip().replace("\\", "/")
        raw_path = raw_path.removeprefix("./")
        start_line = call.args.get("start_line")
        if start_line is None:
            start_line = call.args.get("line_start", 1)
        norm_lines = [line.rstrip() for line in str(result.output).splitlines()]
        while norm_lines and not norm_lines[0]:
            norm_lines.pop(0)
        while norm_lines and not norm_lines[-1]:
            norm_lines.pop()
        digest = hashlib.sha256("\n".join(norm_lines).encode("utf-8")).hexdigest()[:16]
        return f"read:{raw_path}:{start_line}:{result.ok}:{digest}"
    return json.dumps(
        {
            "name": call.name,
            "args": call.args,
            "ok": result.ok,
            "output": result.output,
        },
        sort_keys=True,
    )


def _record_progress_and_check_stop(
    state: LoopState,
    call: Any,
    result: Any,
    *,
    no_progress_threshold: int,
    executed: bool = True,
) -> RunResult | None:
    """Update repeat/no-progress counters; nudge on threshold, stop after sustained stall."""
    sig = _build_tool_signature(call, result)
    count = state.record_call_result(sig)
    if count == 1:
        if executed and call.name == "run" and result.ok:
            state.reset_no_progress()
        return None

    state.consecutive_no_progress += 1
    if count > no_progress_threshold:
        if call.name == "read":
            target = str(call.args.get("path") or "")
            nudge = (
                f"No progress detected: 'read' returned the same unchanged content "
                f"{count} times for '{target}'. Try editing, running tests, or calling finish."
            )
        else:
            nudge = (
                f"No progress detected: '{call.name}' repeated the same "
                f"result {count} times. Try something else."
            )
        state.messages.append({"role": "user", "content": nudge})

    stop_threshold = no_progress_threshold + 3
    if state.consecutive_no_progress >= stop_threshold:
        return _blocked(
            state,
            f"no_progress limit reached: '{call.name}' repeated "
            f"{state.consecutive_no_progress} times without progress",
        )
    return None


def _emit(events: Any, kind: str, data: dict[str, Any]) -> None:
    if events is None:
        return
    if callable(events):
        events(kind, data)
    elif hasattr(events, "emit"):
        events.emit(kind, data)


def _tool_schemas(tools: Any, allowed_names: list[str]) -> list[dict[str, Any]]:
    if isinstance(tools, ToolRegistry):
        return tools.openai_schemas(allowed_names)
    if isinstance(tools, Dispatcher):
        return tools._registry.openai_schemas(allowed_names)
    if isinstance(tools, dict):
        schemas: list[dict[str, Any]] = []
        for name in allowed_names:
            tool = tools.get(name)
            if tool is not None:
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_model.model_json_schema(),
                        },
                    }
                )
        return schemas
    return []


def _execute_tool(tools: Any, call: ToolCall, workspace: str) -> ToolResult:
    if isinstance(tools, Dispatcher):
        return tools.run(call, workspace)
    if isinstance(tools, ToolRegistry):
        return Dispatcher(tools).run(call, workspace)
    if isinstance(tools, dict):
        tool: Tool | None = tools.get(call.name)
        if tool is None:
            return ToolResult(ok=False, output=f"Unknown tool '{call.name}'.")
        try:
            parsed = tool.input_model.model_validate(call.args)
        except ValidationError as exc:
            return ToolResult(
                ok=False,
                output=f"Invalid arguments for '{call.name}': {exc}",
            )
        return tool.run(parsed, workspace)
    return ToolResult(ok=False, output=f"No tool dispatcher configured for '{call.name}'.")


def _request_approval(
    approvals: Any,
    call: ToolCall,
    *,
    run_id: str = "",
    agent: str = "",
    reason: str = "",
    project_id: str = "",
    step: int = 0,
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


def _finalize_result(
    result: RunResult,
    state: LoopState,
    ctx: RunContext,
    git_workspace: GitWorkspace | None,
    protected_paths: tuple[str, ...],
    project_id: str,
    *,
    emit_terminal: bool = True,
) -> RunResult:
    if git_workspace is None:
        if result.status == "done" and emit_terminal:
            _emit(
                ctx.events,
                "done",
                {
                    "step": state.steps,
                    "status": "completed",
                    "completed_by": state.completed_by,
                },
            )
        return result
    try:
        tampered = git_workspace.touched_protected_paths(protected_paths)
        diff = git_workspace.diff()
    except GitWorkspaceError as exc:
        _emit(
            ctx.events,
            "error",
            {
                "stage": "git_workspace_error",
                "project_id": project_id,
                "step": state.steps,
                "error": str(exc),
            },
        )
        return result.model_copy(
            update={
                "status": "failed",
                "branch": git_workspace.branch,
                "reason": f"git_workspace_error: {exc}",
            }
        )

    git_changed = list(diff.changed_files)
    if tampered:
        _emit(
            ctx.events,
            "error",
            {
                "stage": "protected_path_tamper",
                "project_id": project_id,
                "step": state.steps,
                "paths": tampered,
            },
        )
        return result.model_copy(
            update={
                "status": "failed",
                "branch": git_workspace.branch,
                "changed_files": git_changed,
                "reason": f"protected_path_tampered: {', '.join(tampered)}",
            }
        )

    updated = result.model_copy(
        update={
            "branch": git_workspace.branch,
            "changed_files": git_changed,
        }
    )
    if updated.status == "done":
        _emit(
            ctx.events,
            "checkpoint",
            {
                "stage": "git_diff",
                "branch": git_workspace.branch,
                "base_commit": diff.base_commit,
                "changed_files": git_changed,
                "project_id": project_id,
                "step": state.steps,
            },
        )
        if emit_terminal:
            _emit(
                ctx.events,
                "done",
                {
                    "step": state.steps,
                    "status": "completed",
                    "completed_by": state.completed_by,
                },
            )
    return updated


def _blocked(state: LoopState, reason: str) -> RunResult:
    full_reason = reason
    if state.last_error and state.last_error not in reason:
        trimmed_err = trim_output(state.last_error, head_chars=200, tail_chars=200)
        full_reason = f"{reason} | last_error: {trimmed_err}"
    return RunResult(
        task_id=state.task_id,
        status="blocked",
        changed_files=list(state.changed_files),
        tokens_used=state.total_tokens,
        run_id=state.run_id,
        reason=full_reason,
    )


def _failed(state: LoopState, reason: str) -> RunResult:
    return RunResult(
        task_id=state.task_id,
        status="failed",
        changed_files=list(state.changed_files),
        tokens_used=state.total_tokens,
        run_id=state.run_id,
        reason=reason,
    )


def _format_check_evidence(checks: list[CheckResult]) -> str:
    if not checks:
        return "checks: none"
    parts = [f"{c.name}={'pass' if c.passed else 'fail'}" for c in checks]
    return "checks: " + ", ".join(parts)


def _evaluate_finish(
    call: ToolCall,
    result: ToolResult,
    config: AgentConfig,
    ctx: RunContext,
    state: LoopState,
    check_runner: CheckRunner | None,
    output_models: dict[str, type[BaseModel]] | None,
    *,
    git_workspace: GitWorkspace | None = None,
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS,
    project_id: str = "",
    clock: Callable[[], float] = time.monotonic,
) -> RunResult | None:
    if git_workspace is not None:
        try:
            tampered = git_workspace.touched_protected_paths(protected_paths)
        except GitWorkspaceError as exc:
            _emit(
                ctx.events,
                "error",
                {
                    "stage": "git_workspace_error",
                    "project_id": project_id,
                    "step": state.steps,
                    "error": str(exc),
                },
            )
            return _failed(state, f"git_workspace_error: {exc}")
        if tampered:
            _emit(
                ctx.events,
                "error",
                {
                    "stage": "protected_path_tamper",
                    "project_id": project_id,
                    "step": state.steps,
                    "paths": tampered,
                },
            )
            return _failed(state, f"protected_path_tampered: {', '.join(tampered)}")

    if output_models and config.output_model in output_models:
        model_cls = output_models[config.output_model]
        try:
            model_cls.model_validate(call.args)
        except ValidationError as exc:
            state.failed_finishes += 1
            msg = f"finish output validation failed: {exc}"
            state.record_error(msg)
            state.messages.append({"role": "user", "content": msg})
            _emit(
                ctx.events,
                "error",
                {
                    "stage": "finish_validation",
                    "error": trim_output(msg, head_chars=400, tail_chars=400),
                    "message": msg,
                    "loop_state": _state_snapshot(state, clock()),
                },
            )
            return None

    checks: list[CheckResult] = []
    if check_runner is not None:
        try:
            checks = check_runner(config.checks, ctx.sandbox)
        except SandboxCrashedError as exc:
            if ctx.sandbox is None or not hasattr(ctx.sandbox, "restart"):
                return _failed(state, f"Sandbox crashed during finish checks: {exc}")
            try:
                ctx.sandbox.restart()
                checks = check_runner(config.checks, ctx.sandbox)
            except Exception as retry_exc:  # noqa: BLE001 - fatal sandbox boundary
                return _failed(
                    state,
                    f"Sandbox crashed during finish checks after restart: {retry_exc}",
                )
        failed = [c for c in checks if not c.passed]
        if failed:
            state.failed_finishes += 1
            details = "; ".join(f"{c.name}: {c.output}" for c in failed)
            msg = f"finish checks failed: {details}"
            state.record_error(msg)
            state.messages.append({"role": "user", "content": msg})
            _emit(
                ctx.events,
                "error",
                {
                    "stage": "finish_checks",
                    "error": trim_output(msg, head_chars=400, tail_chars=400),
                    "message": msg,
                    "loop_state": _state_snapshot(state, clock()),
                },
            )
            return None

    base_summary = str(call.args.get("summary", result.output)).strip()
    evidence = _format_check_evidence(checks)
    summary = f"{base_summary} ({evidence})" if base_summary else evidence
    return RunResult(
        task_id=state.task_id,
        status="done",
        changed_files=list(state.changed_files),
        summary=summary,
        tokens_used=state.total_tokens,
        run_id=state.run_id,
    )


def _handle_reply_tools(
    reply: ModelReply,
    config: AgentConfig,
    ctx: RunContext,
    state: LoopState,
    workspace: str,
    check_runner: CheckRunner | None,
    output_models: dict[str, type[BaseModel]] | None,
    no_progress_threshold: int,
    *,
    git_workspace: GitWorkspace | None = None,
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS,
    project_id: str = "",
    clock: Callable[[], float] = time.monotonic,
) -> RunResult | None:
    if reply.text or reply.tool_calls:
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": reply.text,
        }
        if reply.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.args),
                    },
                }
                for tc in reply.tool_calls
            ]
        state.messages.append(assistant_msg)

    step_changed = False
    for call in reply.tool_calls:
        if call.id in state.seen_call_ids:
            state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": f"Duplicate tool call id '{call.id}' ignored.",
                }
            )
            continue
        state.seen_call_ids.add(call.id)

        _emit(
            ctx.events,
            "tool_call",
            {
                "step": state.steps,
                "id": call.id,
                "name": call.name,
                "args": _sanitize_tool_args(call.args),
            },
        )
        decision = ctx.policy.check(config.name, call)
        executed = False
        if decision.action == "deny":
            _emit(
                ctx.events,
                "permission_decided",
                {
                    "step": state.steps,
                    "call_id": call.id,
                    "call": call.name,
                    "decision": "deny",
                    "approved": False,
                    "reason": decision.reason,
                },
            )
            result = ToolResult(ok=False, output=decision.reason or "Denied by policy.")
        elif decision.action == "ask":
            _emit(
                ctx.events,
                "permission_asked",
                {
                    "step": state.steps,
                    "call_id": call.id,
                    "call": call.name,
                    "reason": decision.reason,
                },
            )
            try:
                result = _request_approval(
                    ctx.approvals,
                    call,
                    run_id=state.run_id,
                    agent=config.name,
                    reason=decision.reason,
                    project_id=project_id,
                    step=state.steps,
                )
            except ApprovalPending as exc:
                return _blocked(state, f"waiting_for_approval: {exc.request.request_id}")
            _emit(
                ctx.events,
                "permission_decided",
                {
                    "step": state.steps,
                    "call_id": call.id,
                    "call": call.name,
                    "decision": "allow" if result.ok else "deny",
                    "approved": result.ok,
                },
            )
            if result.ok:
                executed = True
                try:
                    result = _execute_tool(ctx.tools, call, workspace)
                except SandboxCrashedError as exc:
                    if ctx.sandbox is None or not hasattr(ctx.sandbox, "restart"):
                        return _failed(state, f"Sandbox crashed: {exc}")
                    try:
                        ctx.sandbox.restart()
                        result = _execute_tool(ctx.tools, call, workspace)
                    except Exception as retry_exc:  # noqa: BLE001 - fatal sandbox boundary
                        return _failed(state, f"Sandbox crashed after restart: {retry_exc}")
                except Exception as exc:  # noqa: BLE001 - fatal tool boundary
                    return _failed(state, f"Tool '{call.name}' crashed: {exc}")
        else:
            _emit(
                ctx.events,
                "permission_decided",
                {
                    "step": state.steps,
                    "call_id": call.id,
                    "call": call.name,
                    "decision": "allow",
                    "approved": True,
                },
            )
            executed = True
            try:
                result = _execute_tool(ctx.tools, call, workspace)
            except SandboxCrashedError as exc:
                if ctx.sandbox is None or not hasattr(ctx.sandbox, "restart"):
                    return _failed(state, f"Sandbox crashed: {exc}")
                try:
                    ctx.sandbox.restart()
                    result = _execute_tool(ctx.tools, call, workspace)
                except Exception as retry_exc:  # noqa: BLE001 - fatal sandbox boundary
                    return _failed(state, f"Sandbox crashed after restart: {retry_exc}")
            except Exception as exc:  # noqa: BLE001 - fatal tool boundary
                return _failed(state, f"Tool '{call.name}' crashed: {exc}")

        if (
            call.name == "run"
            and not result.ok
            and result.output.startswith("Command timed out.")
            and "narrow" not in result.output.lower()
        ):
            result = ToolResult(
                ok=False,
                output=(
                    f"{result.output}\n"
                    "Hint: narrow the command (e.g. run a single test file or smaller scope)."
                ),
            )

        if result.ok and call.name in {"write", "edit"}:
            step_changed = True
            state.reset_no_progress()
            changed_path = call.args.get("path")
            if isinstance(changed_path, str) and changed_path:
                state.invalidate_read_signatures(changed_path)
                if changed_path not in state.changed_files:
                    state.changed_files.append(changed_path)

        trimmed_output = trim_output(result.output)
        state.messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": trimmed_output,
            }
        )
        tool_output_len = len(result.output)
        if tool_output_len > _MAX_LOGGED_OUTPUT_CHARS:
            logged_output = trim_output(
                result.output,
                head_chars=_MAX_LOGGED_OUTPUT_CHARS // 2,
                tail_chars=_MAX_LOGGED_OUTPUT_CHARS // 2,
            )
            tool_event: dict[str, Any] = {
                "call_id": call.id,
                "call": call.name,
                "ok": result.ok,
                "executed": executed,
                "args": _sanitize_tool_args(call.args),
                "output": logged_output,
                "output_length": tool_output_len,
                "output_truncated": True,
            }
        else:
            tool_event = {
                "call_id": call.id,
                "call": call.name,
                "ok": result.ok,
                "executed": executed,
                "args": _sanitize_tool_args(call.args),
                "output": result.output,
            }
        _emit(ctx.events, "tool_result", tool_event)

        if call.name == "finish":
            if result.ok:
                done = _evaluate_finish(
                    call,
                    result,
                    config,
                    ctx,
                    state,
                    check_runner,
                    output_models,
                    git_workspace=git_workspace,
                    protected_paths=protected_paths,
                    project_id=project_id,
                    clock=clock,
                )
                if done is not None:
                    if done.status == "done":
                        state.completed_by = "finish"
                        _emit(
                            ctx.events,
                            "checkpoint",
                            {"stage": "completion", "completed_by": "finish"},
                        )
                    return done
            else:
                state.failed_finishes += 1
                err_msg = f"finish: {result.output}"
                state.record_error(err_msg)
                _emit(
                    ctx.events,
                    "error",
                    {
                        "stage": "finish_validation",
                        "step": state.steps,
                        "error": trim_output(err_msg, head_chars=400, tail_chars=400),
                        "message": err_msg,
                        "loop_state": _state_snapshot(state, clock()),
                    },
                )
            continue

        if call.name != "finish":
            if result.ok:
                state.clear_error()
            else:
                state.record_error(f"{call.name}: {result.output}")
            stop_result = _record_progress_and_check_stop(
                state,
                call,
                result,
                no_progress_threshold=no_progress_threshold,
                executed=executed,
            )
            if stop_result is not None:
                return stop_result

    if step_changed and git_workspace is not None:
        commit_sha = git_workspace.commit(f"checkpoint step {state.steps}")
        _emit(
            ctx.events,
            "checkpoint",
            {
                "stage": "step_checkpoint",
                "step": state.steps,
                "commit": commit_sha,
                "log_position": getattr(ctx.events, "position", None),
                "changed_files": list(state.changed_files),
                "loop_state": _state_snapshot(state, clock()),
            },
        )
    return None


def _try_plain_text_finish(
    reply: ModelReply,
    config: AgentConfig,
    ctx: RunContext,
    state: LoopState,
    check_runner: CheckRunner | None,
    output_models: dict[str, type[BaseModel]] | None,
    *,
    git_workspace: GitWorkspace | None = None,
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS,
    project_id: str = "",
) -> tuple[bool, RunResult | None]:
    """Run finish policy and done checks for a valid plain-text fallback reply.

    Allowed only when:
    1. Reply is not provider-rejected / adapter error text.
    2. stop_reason == "stop".
    3. At least one file has changed.
    4. All configured checks pass (with a check_runner).
    """
    if _is_rejected_reply(reply):
        return False, None
    if reply.stop_reason != "stop":
        return False, None
    trimmed = (reply.text or "").strip()
    if not trimmed or not state.changed_files or not config.checks or check_runner is None:
        return False, None

    state.consecutive_nudges = 0
    synthetic_call = ToolCall(
        id=f"plain_finish_{state.steps}",
        name="finish",
        args={"summary": trimmed},
    )
    decision = ctx.policy.check(config.name, synthetic_call)
    if decision.action == "deny":
        reason = decision.reason or "Denied by policy."
        _emit(
            ctx.events,
            "permission_decided",
            {
                "step": state.steps,
                "call_id": synthetic_call.id,
                "call": "finish",
                "decision": "deny",
                "approved": False,
                "reason": reason,
                "text_fallback": True,
            },
        )
        state.failed_finishes += 1
        state.record_error(f"finish: {reason}")
        state.messages.append({"role": "assistant", "content": trimmed})
        state.messages.append({"role": "user", "content": f"finish denied: {reason}"})
        return True, None
    if decision.action == "ask":
        try:
            approval = _request_approval(
                ctx.approvals,
                synthetic_call,
                run_id=state.run_id,
                agent=config.name,
                reason=decision.reason,
                project_id=project_id,
                step=state.steps,
            )
        except ApprovalPending as exc:
            return True, _blocked(state, f"waiting_for_approval: {exc.request.request_id}")
        _emit(
            ctx.events,
            "permission_decided",
            {
                "step": state.steps,
                "call_id": synthetic_call.id,
                "call": "finish",
                "decision": "allow" if approval.ok else "deny",
                "approved": approval.ok,
                "text_fallback": True,
            },
        )
        if not approval.ok:
            state.failed_finishes += 1
            state.record_error(f"finish: {approval.output}")
            state.messages.append({"role": "assistant", "content": trimmed})
            state.messages.append({"role": "user", "content": f"finish denied: {approval.output}"})
            return True, None
    else:
        _emit(
            ctx.events,
            "permission_decided",
            {
                "step": state.steps,
                "call_id": synthetic_call.id,
                "call": "finish",
                "decision": "allow",
                "approved": True,
                "text_fallback": True,
            },
        )

    state.messages.append({"role": "assistant", "content": trimmed})
    done = _evaluate_finish(
        synthetic_call,
        ToolResult(ok=True, output=trimmed),
        config,
        ctx,
        state,
        check_runner,
        output_models,
        git_workspace=git_workspace,
        protected_paths=protected_paths,
        project_id=project_id,
    )
    if done is not None and done.status == "done":
        state.completed_by = "text_fallback"
        _emit(
            ctx.events,
            "checkpoint",
            {"stage": "completion", "completed_by": "text_fallback"},
        )
    return True, done


def _resolve_price_model_id(
    model_name: str,
    prices: PriceTable,
    models_path: Path = Path("configs/models.yaml"),
) -> str:
    if model_name in prices.models:
        return model_name
    if models_path.is_file():
        from backend.harness.config import ConfigError, load_models

        try:
            models_cfg = load_models(models_path)
            spec = models_cfg.models.get(model_name)
            if spec is not None and spec.model_id in prices.models:
                return spec.model_id
        except (ConfigError, OSError, ValueError):
            return model_name
    return model_name


def run_agent(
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
    initial_state: LoopState | None = None,
    prices: PriceTable | None = None,
    compaction: CompactionConfig | None = None,
    emit_terminal: bool = True,
    use_context_builder: bool = False,
    repo_map_max_chars: int = 1200,
    repo_map_max_files: int = 80,
) -> RunResult:
    """Execute the bounded H5.1 agent loop against an injected RunContext."""
    if initial_state is None:
        from backend.harness.oh.loop import load_harness_loop_mode, run_agent_openhands

        if load_harness_loop_mode() == "openhands":
            return run_agent_openhands(
                config,
                inputs,
                ctx,
                workspace=workspace,
                check_runner=check_runner,
                output_models=output_models,
                clock=clock,
                max_tokens=max_tokens,
                min_call_tokens=min_call_tokens,
                no_progress_threshold=no_progress_threshold,
                run_id=run_id,
                git_workspace=git_workspace,
                protected_paths=protected_paths,
                project_id=project_id,
            )

    if initial_state is not None:
        state = initial_state
        resolved_run_id = state.run_id
    else:
        resolved_run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
        task_id = str(getattr(inputs, "task_id", ""))
        if use_context_builder:
            from backend.harness.context.builder import (
                ContextBudgets,
                ContextBuilder,
                ContextSections,
            )
            from backend.harness.context.repo_map import build_repo_map

            repo_map_text = build_repo_map(
                workspace,
                max_chars=repo_map_max_chars,
                max_files=repo_map_max_files,
            )
            built_ctx = ContextBuilder(
                ContextBudgets(repo_map_chars=repo_map_max_chars)
            ).build(
                ContextSections(
                    agent_rules=_load_system_prompt(config),
                    task=_format_task_message(config, inputs),
                    repo_map=repo_map_text,
                )
            )
            initial_messages = built_ctx.messages
        else:
            initial_messages = [
                {"role": "system", "content": _load_system_prompt(config)},
                {"role": "user", "content": _format_task_message(config, inputs)},
            ]
        state = LoopState(
            run_id=resolved_run_id,
            task_id=task_id,
            started_at=clock(),
            messages=initial_messages,
        )

    meter: CostMeter | None = None
    price_model_id = config.model
    if prices is not None:
        price_model_id = _resolve_price_model_id(config.model, prices)
        if price_model_id in prices.models:
            meter = CostMeter(
                prices,
                token_cap=config.limits.token_cap,
                cost_cap_usd=config.limits.cost_cap_usd,
            )
            meter.total_input_tokens = state.input_tokens
            meter.total_output_tokens = state.output_tokens
            meter.total_cost_usd = state.total_cost_usd
    if git_workspace is not None:
        wt_resolved = git_workspace.worktree_path.resolve()
        ws_resolved = Path(workspace).resolve()
        if ws_resolved != wt_resolved:
            return _failed(
                state,
                f"workspace_mismatch: workspace '{ws_resolved}' != worktree '{wt_resolved}'",
            ).model_copy(update={"branch": git_workspace.branch})
        input_ws = getattr(inputs, "workspace", None)
        if isinstance(input_ws, str) and input_ws.strip():
            in_ws_resolved = Path(input_ws).resolve()
            if in_ws_resolved != wt_resolved:
                return _failed(
                    state,
                    f"workspace_mismatch: inputs.workspace '{in_ws_resolved}' != worktree '{wt_resolved}'",
                ).model_copy(update={"branch": git_workspace.branch})
        if isinstance(ctx.approvals, ApprovalManager):
            try:
                ctx.approvals.validate_audit_path(wt_resolved)
            except ValueError as exc:
                return _failed(state, f"audit_path_inside_workspace: {exc}").model_copy(
                    update={"branch": git_workspace.branch}
                )

    schemas = _tool_schemas(ctx.tools, config.tools)
    if initial_state is None:
        session_data: dict[str, Any] = {
            "step": 0,
            "agent": config.name,
            "model": config.model,
            "run_id": resolved_run_id,
            "limits": config.limits.model_dump(),
        }
        if git_workspace is not None:
            session_data["base_commit"] = git_workspace.base_commit
        _emit(
            ctx.events,
            "session_started",
            session_data,
        )
    else:
        _emit(
            ctx.events,
            "checkpoint",
            {
                "stage": "resume",
                "step": state.steps,
                "run_id": resolved_run_id,
            },
        )

    while True:
        if hasattr(ctx.model, "pop_paused_seconds"):
            state.paused_seconds += float(ctx.model.pop_paused_seconds())
        stop_reason = check_limits(state, config.limits, clock())
        if stop_reason is not None:
            _emit(
                ctx.events,
                "limit",
                {"step": state.steps, "reason": stop_reason},
            )
            return _finalize_result(
                _blocked(state, stop_reason),
                state,
                ctx,
                git_workspace,
                protected_paths,
                project_id,
            )

        effective_max_tokens = remaining_max_tokens(
            state,
            config.limits,
            max_tokens,
            min_call_tokens=min_call_tokens,
        )
        if effective_max_tokens is None:
            limit_reason = (
                f"token_cap budget too small for a useful call "
                f"({config.limits.token_cap - state.total_tokens} remaining)"
            )
            _emit(
                ctx.events,
                "limit",
                {"step": state.steps, "reason": limit_reason},
            )
            return _finalize_result(
                _blocked(
                    state,
                    limit_reason,
                ),
                state,
                ctx,
                git_workspace,
                protected_paths,
                project_id,
            )

        if compaction is not None:
            compaction_result = compact_history(state.messages, schemas, config=compaction)
            if compaction_result.compacted:
                state.messages = compaction_result.messages
                _emit(
                    ctx.events,
                    "checkpoint",
                    {
                        "stage": "compact",
                        "step": state.steps + 1,
                        "before_tokens": compaction_result.before_tokens,
                        "after_tokens": compaction_result.after_tokens,
                        "dropped_turns": compaction_result.dropped_turns,
                        "kept_turns": compaction_result.kept_turns,
                        "progress_file": compaction_result.progress_file,
                    },
                )

        state.steps += 1
        try:
            reply = ctx.model.call(
                state.messages,
                schemas,
                model=config.model,
                max_tokens=effective_max_tokens,
            )
        except ContextTooLongError as exc:
            if hasattr(ctx.model, "pop_paused_seconds"):
                state.paused_seconds += float(ctx.model.pop_paused_seconds())
            compacted, trimmed_count = trim_tool_history(
                state.messages,
                schemas,
                threshold_tokens=None,
                keep_recent_tool_calls=0,
                force=True,
            )
            if trimmed_count <= 0:
                return _finalize_result(
                    _blocked(state, f"context_too_long: {exc}"),
                    state,
                    ctx,
                    git_workspace,
                    protected_paths,
                    project_id,
                )
            state.messages = compacted
            _emit(
                ctx.events,
                "checkpoint",
                {"stage": "compact", "trimmed_count": trimmed_count, "step": state.steps},
            )
            try:
                reply = ctx.model.call(
                    state.messages,
                    schemas,
                    model=config.model,
                    max_tokens=effective_max_tokens,
                )
            except (ContextTooLongError, RateLimitError, ServerError) as retry_exc:
                if hasattr(ctx.model, "pop_paused_seconds"):
                    state.paused_seconds += float(ctx.model.pop_paused_seconds())
                return _finalize_result(
                    _blocked(state, f"Model call suspended: {retry_exc}"),
                    state,
                    ctx,
                    git_workspace,
                    protected_paths,
                    project_id,
                )
            except Exception as retry_exc:  # noqa: BLE001 - fatal model boundary
                if hasattr(ctx.model, "pop_paused_seconds"):
                    state.paused_seconds += float(ctx.model.pop_paused_seconds())
                return _finalize_result(
                    _failed(state, f"Model call failed: {retry_exc}"),
                    state,
                    ctx,
                    git_workspace,
                    protected_paths,
                    project_id,
                )
        except (RateLimitError, ServerError, OversizedCallError) as exc:
            if hasattr(ctx.model, "pop_paused_seconds"):
                state.paused_seconds += float(ctx.model.pop_paused_seconds())
            return _finalize_result(
                _blocked(state, f"Model call suspended: {exc}"),
                state,
                ctx,
                git_workspace,
                protected_paths,
                project_id,
            )
        except MalformedToolCallError as exc:
            if hasattr(ctx.model, "pop_paused_seconds"):
                state.paused_seconds += float(ctx.model.pop_paused_seconds())
            err_msg = f"Malformed tool call: {exc}. Respond with valid JSON arguments."
            state.record_error(f"malformed_tool_call: {exc}")
            state.messages.append({"role": "user", "content": err_msg})
            _emit(
                ctx.events,
                "error",
                {
                    "step": state.steps,
                    "stage": "malformed_tool_call",
                    "error": str(exc),
                    "message": err_msg,
                    "loop_state": _state_snapshot(state, clock()),
                },
            )
            continue
        except Exception as exc:  # noqa: BLE001 - fatal model boundary
            if hasattr(ctx.model, "pop_paused_seconds"):
                state.paused_seconds += float(ctx.model.pop_paused_seconds())
            return _finalize_result(
                _failed(state, f"Model call failed: {exc}"),
                state,
                ctx,
                git_workspace,
                protected_paths,
                project_id,
            )
        if hasattr(ctx.model, "pop_paused_seconds"):
            state.paused_seconds += float(ctx.model.pop_paused_seconds())
        state.record_usage(reply.usage)
        call_cost_usd = reply.usage.cost_usd
        if meter is not None:
            breakdown = meter.record(reply.usage, price_model_id)
            if reply.usage.cost_usd == 0.0 and breakdown.cost_usd > 0.0:
                state.total_cost_usd += breakdown.cost_usd
                call_cost_usd = breakdown.cost_usd
        rejected = _is_rejected_reply(reply)
        reply_payload = reply.model_dump(mode="json")
        if reply_payload.get("tool_calls"):
            reply_payload["tool_calls"] = [
                {
                    **tc_dict,
                    "args": _sanitize_tool_args(tc_dict.get("args") or {}),
                }
                for tc_dict in reply_payload["tool_calls"]
            ]
        model_event: dict[str, Any] = {
            "step": state.steps,
            "model": config.model,
            "input_tokens": reply.usage.input_tokens,
            "output_tokens": reply.usage.output_tokens,
            "cost_usd": call_cost_usd,
            "reply": reply_payload,
            "loop_state": _state_snapshot(state, clock()),
        }
        if rejected:
            model_event["rejected"] = True
        if reply.text:
            model_event["text"] = trim_output(reply.text, head_chars=300, tail_chars=200)
        if reply.stop_reason:
            model_event["stop_reason"] = reply.stop_reason
        if reply.tool_calls:
            model_event["tool_calls"] = [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "args": _sanitize_tool_args(tc.args),
                }
                for tc in reply.tool_calls
            ]
        _emit(ctx.events, "model_call", model_event)

        warn_payload = check_budget_warning(state, config.limits)
        if warn_payload is not None:
            state.budget_warned = True
            _emit(ctx.events, "budget_warning", warn_payload)

        if rejected:
            reason = f"Provider rejected response ({reply.stop_reason or 'rejected'})"
            _emit(
                ctx.events,
                "error",
                {
                    "stage": "provider_rejection",
                    "stop_reason": reply.stop_reason,
                    "error": trim_output(reply.text or reason, head_chars=400, tail_chars=400),
                },
            )
            state.nudges += 1
            state.consecutive_nudges += 1
            state.record_error(reason)
            state.messages.append({"role": "user", "content": NUDGE_MESSAGE})
            _emit(
                ctx.events,
                "error",
                {
                    "stage": "nudge",
                    "step": state.steps,
                    "message": NUDGE_MESSAGE,
                    "loop_state": _state_snapshot(state, clock()),
                },
            )
            continue

        if not reply.tool_calls:
            handled, done_result = _try_plain_text_finish(
                reply,
                config,
                ctx,
                state,
                check_runner,
                output_models,
                git_workspace=git_workspace,
                protected_paths=protected_paths,
                project_id=project_id,
            )
            if handled:
                if done_result is not None:
                    return _finalize_result(
                        done_result,
                        state,
                        ctx,
                        git_workspace,
                        protected_paths,
                        project_id,
                        emit_terminal=emit_terminal,
                    )
                continue
            state.nudges += 1
            state.consecutive_nudges += 1
            if state.consecutive_nudges > 2:
                state.record_error("No tool call after 2 nudges")
            state.messages.append({"role": "user", "content": NUDGE_MESSAGE})
            _emit(
                ctx.events,
                "error",
                {
                    "stage": "nudge",
                    "step": state.steps,
                    "message": NUDGE_MESSAGE,
                    "loop_state": _state_snapshot(state, clock()),
                },
            )
            continue

        state.consecutive_nudges = 0
        done_result = _handle_reply_tools(
            reply,
            config,
            ctx,
            state,
            workspace,
            check_runner,
            output_models,
            no_progress_threshold,
            git_workspace=git_workspace,
            protected_paths=protected_paths,
            project_id=project_id,
            clock=clock,
        )
        if done_result is not None:
            return _finalize_result(
                done_result,
                state,
                ctx,
                git_workspace,
                protected_paths,
                project_id,
                emit_terminal=emit_terminal,
            )
