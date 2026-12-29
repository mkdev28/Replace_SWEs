"""Adapt harness Tool objects into OpenHands SDK tools (M48).

Only modules inside ``backend.harness.oh`` may import ``openhands``.
All ``openhands`` imports in this module are lazy so callers can invoke
:func:`ensure_isolated_home` before ``openhands`` is imported.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, create_model

from backend.harness.approvals import (
    ApprovalManager,
    ApprovalPending,
    ApprovalRequest,
    scrub_args,
)
from backend.harness.context.trim import trim_output
from backend.harness.policy.engine import PolicyEngine
from backend.harness.policy.scrub import scrub_secrets
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.registry import ToolRegistry
from backend.schemas.model import ToolCall
from backend.schemas.tool import Tool, ToolResult

_ISOLATED_HOME_DIR: Path | None = None
_ACTION_CLASS_CACHE: dict[tuple[str, type[BaseModel]], type[Any]] = {}


def ensure_isolated_home() -> Path:
    """Point HOME and USERPROFILE to an empty temp directory before importing openhands."""
    global _ISOLATED_HOME_DIR
    if (
        _ISOLATED_HOME_DIR is not None
        and _ISOLATED_HOME_DIR.is_dir()
        and os.environ.get("HOME") == str(_ISOLATED_HOME_DIR)
        and os.environ.get("USERPROFILE") == str(_ISOLATED_HOME_DIR)
    ):
        return _ISOLATED_HOME_DIR

    if "openhands" in sys.modules and _ISOLATED_HOME_DIR is None:
        raise RuntimeError(
            "openhands was imported before ensure_isolated_home() was called."
        )

    iso_home = Path(tempfile.mkdtemp(prefix="oh_iso_home_"))
    os.environ["HOME"] = str(iso_home)
    os.environ["USERPROFILE"] = str(iso_home)
    os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
    _ISOLATED_HOME_DIR = iso_home
    return iso_home


def _require_isolated_home() -> None:
    if (
        _ISOLATED_HOME_DIR is None
        or os.environ.get("HOME") != str(_ISOLATED_HOME_DIR)
        or os.environ.get("USERPROFILE") != str(_ISOLATED_HOME_DIR)
    ):
        if "openhands" in sys.modules:
            raise RuntimeError(
                "ensure_isolated_home() must be called before importing openhands."
            )
        raise RuntimeError(
            "ensure_isolated_home() must be called before build_openhands_tools()."
        )


def agent_tool_kwargs() -> dict[str, Any]:
    """Return Agent kwargs that disable built-in tools and extra SDK schema fields."""
    return {
        "include_default_tools": [],
        "include_security_risk_prediction": False,
        "include_action_summary": False,
    }


@dataclass
class AdapterState:
    """Per-run mutable state tracked across adapted OpenHands tool calls."""

    finish_succeeded: bool = False
    finish_output: dict[str, Any] | None = None
    finish_error: str | None = None
    approval_pending: ApprovalRequest | None = None
    stopped_reason: str | None = None
    changed_files: list[str] = field(default_factory=list)
    step: int = 0


def _emit(events: Any, kind: str, data: dict[str, Any]) -> None:
    if events is None:
        return
    if callable(events):
        events(kind, data)
    elif hasattr(events, "emit"):
        events.emit(kind, data)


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


def _get_or_create_action_class(tool_name: str, input_model: type[BaseModel]) -> type[Any]:
    """Create each OpenHands Action subclass once per (tool_name, input_model) and reuse it."""
    from openhands.sdk import Action

    cache_key = (tool_name, input_model)
    cached = _ACTION_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    schema_json = json.dumps(input_model.model_json_schema(), sort_keys=True)
    schema_hash = hashlib.sha256(
        f"{tool_name}:{input_model.__qualname__}:{schema_json}".encode()
    ).hexdigest()[:10]
    safe_name = "".join(ch if ch.isalnum() else "_" for ch in tool_name)
    cls_name = f"HarnessAction_{safe_name}_{schema_hash}"

    lenient_base = globals().get("LenientAction")
    if lenient_base is None:
        lenient_base = type(
            "LenientAction",
            (Action,),
            {
                "model_config": ConfigDict(**{**Action.model_config, "extra": "ignore"}),
                "__module__": __name__,
            },
        )
        globals()["LenientAction"] = lenient_base

    field_definitions: dict[str, Any] = {
        fname: (finfo.annotation, finfo)
        for fname, finfo in input_model.model_fields.items()
    }
    action_cls = create_model(cls_name, __base__=lenient_base, **field_definitions)
    _ACTION_CLASS_CACHE[cache_key] = action_cls
    return action_cls


def adapt_tool(
    tool: Tool,
    *,
    dispatcher: Dispatcher,
    workspace: str,
    agent_name: str,
    policy: PolicyEngine,
    state: AdapterState,
    approvals: Any = None,
    events: Any = None,
    run_id: str = "",
    project_id: str = "",
    binding_id: str | None = None,
    on_approval_pending: Callable[[ApprovalRequest], None] | None = None,
    head_chars: int = 2000,
    tail_chars: int = 2000,
) -> tuple[Any, str]:
    """Adapt one harness Tool into an OpenHands Tool spec (per-run registration)."""
    _require_isolated_home()

    from openhands.sdk import Observation, ToolDefinition, register_tool
    from openhands.sdk.tool import Tool as OHTool
    from openhands.sdk.tool import ToolAnnotations, ToolExecutor

    action_cls = _get_or_create_action_class(tool.name, tool.input_model)

    adapted_obs_cls = globals().get("AdaptedObservation")
    if adapted_obs_cls is None:
        adapted_obs_cls = type(
            "AdaptedObservation",
            (Observation,),
            {"__module__": __name__},
        )
        globals()["AdaptedObservation"] = adapted_obs_cls
    AdaptedObservation = adapted_obs_cls

    class AdaptedToolExecutor(ToolExecutor[Any, Any]):
        def __call__(
            self,
            action: Any,
            conversation: Any = None,
        ) -> AdaptedObservation:
            if state.approval_pending is not None:
                return AdaptedObservation.from_text(
                    f"Halted: waiting for approval ({state.approval_pending.request_id}).",
                    is_error=True,
                )
            if state.stopped_reason is not None:
                return AdaptedObservation.from_text(
                    f"Halted: {state.stopped_reason}",
                    is_error=True,
                )

            raw_args = action.model_dump()
            args = {
                k: v for k, v in raw_args.items() if k in tool.input_model.model_fields
            }
            safe_args = scrub_args(args)
            call_id = f"{tool.name}_{uuid.uuid4().hex[:12]}"
            call = ToolCall(id=call_id, name=tool.name, args=args)

            _emit(
                events,
                "tool_call",
                {
                    "step": state.step,
                    "id": call.id,
                    "name": call.name,
                    "args": safe_args,
                },
            )

            decision = policy.check(agent_name, call)
            if decision.action == "deny":
                reason = decision.reason or "Denied by policy."
                _emit(
                    events,
                    "permission_decided",
                    {
                        "step": state.step,
                        "call": call.name,
                        "decision": "deny",
                        "reason": reason,
                        "args": safe_args,
                    },
                )
                if call.name == "finish":
                    state.finish_succeeded = False
                    state.finish_error = f"Denied by policy: {reason}"
                return AdaptedObservation.from_text(
                    f"Denied by policy: {reason}",
                    is_error=True,
                )

            if decision.action == "ask":
                _emit(
                    events,
                    "permission_asked",
                    {
                        "step": state.step,
                        "call": call.name,
                        "reason": decision.reason,
                        "args": safe_args,
                    },
                )
                try:
                    approval = _request_approval(
                        approvals,
                        call,
                        run_id=run_id,
                        agent=agent_name,
                        reason=decision.reason,
                        project_id=project_id,
                        step=state.step,
                    )
                except ApprovalPending as exc:
                    state.approval_pending = exc.request
                    if on_approval_pending is not None:
                        on_approval_pending(exc.request)
                    if conversation is not None and hasattr(conversation, "pause"):
                        conversation.pause()
                    if call.name == "finish":
                        state.finish_succeeded = False
                        state.finish_error = f"waiting_for_approval: {exc.request.request_id}"
                    return AdaptedObservation.from_text(
                        f"Approval pending ({exc.request.request_id}): {exc.request.reason}",
                        is_error=True,
                    )

                _emit(
                    events,
                    "permission_decided",
                    {
                        "step": state.step,
                        "call": call.name,
                        "decision": "allow" if approval.ok else "deny",
                        "approved": approval.ok,
                        "args": safe_args,
                    },
                )
                if not approval.ok:
                    if call.name == "finish":
                        state.finish_succeeded = False
                        state.finish_error = approval.output
                    return AdaptedObservation.from_text(approval.output, is_error=True)

            try:
                result = dispatcher.run(call, workspace)
            except Exception as exc:  # noqa: BLE001 - tool errors must not crash the run
                err_msg = scrub_secrets(f"Tool '{call.name}' error: {exc}")
                if call.name == "finish":
                    state.finish_succeeded = False
                    state.finish_error = err_msg
                _emit(
                    events,
                    "tool_result",
                    {
                        "call": call.name,
                        "ok": False,
                        "args": safe_args,
                        "output": err_msg,
                    },
                )
                return AdaptedObservation.from_text(err_msg, is_error=True)

            if result.ok and call.name in {"write", "edit"}:
                changed_path = args.get("path")
                if (
                    isinstance(changed_path, str)
                    and changed_path
                    and changed_path not in state.changed_files
                ):
                    state.changed_files.append(changed_path)

            if call.name == "finish":
                if result.ok:
                    state.finish_succeeded = True
                    state.finish_error = None
                    try:
                        state.finish_output = json.loads(result.output)
                    except json.JSONDecodeError:
                        state.finish_output = {"raw": result.output}
                else:
                    state.finish_succeeded = False
                    state.finish_error = result.output

            scrubbed_output = scrub_secrets(result.output)
            trimmed_output = trim_output(
                scrubbed_output,
                head_chars=head_chars,
                tail_chars=tail_chars,
            )
            _emit(
                events,
                "tool_result",
                {
                    "call": call.name,
                    "ok": result.ok,
                    "args": safe_args,
                    "output": trimmed_output,
                },
            )
            return AdaptedObservation.from_text(trimmed_output, is_error=not result.ok)

    is_read_only = tool.name in {"read", "search", "finish"}
    executor = AdaptedToolExecutor()

    spec_id = binding_id or run_id or uuid.uuid4().hex[:12]
    safe_tool = "".join(ch if ch.isalnum() else "_" for ch in tool.name)
    safe_spec = "".join(ch if ch.isalnum() else "_" for ch in spec_id)
    def_cls_name = f"HarnessToolDef_{safe_tool}_{safe_spec}"

    def _create_tool_def(
        cls: type[Any],
        conv_state: Any = None,
        **params: Any,
    ) -> Sequence[Any]:
        return [
            cls(
                action_type=action_cls,
                observation_type=AdaptedObservation,
                description=tool.description,
                executor=executor,
                annotations=ToolAnnotations(
                    title=tool.name,
                    readOnlyHint=is_read_only,
                    destructiveHint=tool.name in {"write", "edit", "run"},
                    idempotentHint=is_read_only,
                    openWorldHint=False,
                ),
            )
        ]

    tool_def_cls = type(
        def_cls_name,
        (ToolDefinition[Any, AdaptedObservation],),
        {
            "__module__": __name__,
            "name": tool.name,
            "create": classmethod(_create_tool_def),
        },
    )
    globals()[def_cls_name] = tool_def_cls

    spec_key = f"oh.{tool.name}.{spec_id}"
    register_tool(spec_key, tool_def_cls)
    return OHTool(name=spec_key), spec_key


def build_openhands_tools(
    registry: ToolRegistry,
    *,
    workspace: str,
    agent_name: str,
    policy: PolicyEngine,
    tool_names: Sequence[str] | None = None,
    approvals: Any = None,
    events: Any = None,
    run_id: str = "",
    project_id: str = "",
    state: AdapterState | None = None,
    binding_id: str | None = None,
    on_approval_pending: Callable[[ApprovalRequest], None] | None = None,
    head_chars: int = 2000,
    tail_chars: int = 2000,
) -> tuple[list[Any], AdapterState]:
    """Build per-run OpenHands Tool specs for all selected tools in registry."""
    _require_isolated_home()

    selected = (
        [registry.get(name) for name in tool_names]
        if tool_names is not None
        else registry.list_tools()
    )
    adapter_state = state if state is not None else AdapterState()
    dispatcher = Dispatcher(registry)
    resolved_binding = binding_id or run_id or uuid.uuid4().hex[:12]

    oh_tools: list[Any] = []
    for tool in selected:
        oh_tool, _ = adapt_tool(
            tool,
            dispatcher=dispatcher,
            workspace=workspace,
            agent_name=agent_name,
            policy=policy,
            state=adapter_state,
            approvals=approvals,
            events=events,
            run_id=run_id,
            project_id=project_id,
            binding_id=resolved_binding,
            on_approval_pending=on_approval_pending,
            head_chars=head_chars,
            tail_chars=tail_chars,
        )
        oh_tools.append(oh_tool)

    return oh_tools, adapter_state
