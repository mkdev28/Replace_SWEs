import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.harness.context.trim import trim_output
from backend.harness.events.jsonl import read_events
from backend.harness.loop.runner import (
    CheckRunner,
    RunContext,
    _format_task_message,
    _load_system_prompt,
    run_agent,
)
from backend.harness.loop.state import LoopState
from backend.harness.sandbox.docker_sandbox import DEFAULT_PROTECTED_PATHS
from backend.harness.sandbox.git_workspace import GitWorkspace
from backend.harness.state import rebuild_run_state
from backend.schemas.config import AgentConfig
from backend.schemas.events import Event, EventKind
from backend.schemas.model import ModelReply
from backend.schemas.run import RunResult
from backend.schemas.state import RunState


class ResumeError(RuntimeError):
    """Raised when a run cannot be resumed from its event log."""


def _rebuild_messages(
    events: Sequence[Event],
    config: AgentConfig,
    inputs: Any,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _load_system_prompt(config)},
        {"role": "user", "content": _format_task_message(config, inputs)},
    ]

    pending_reply: ModelReply | None = None
    pending_results: list[dict[str, Any]] = []

    def _flush_pending() -> None:
        nonlocal pending_reply, pending_results
        if pending_reply is None:
            return
        if pending_reply.tool_calls:
            if len(pending_results) == len(pending_reply.tool_calls):
                messages.append(
                    {
                        "role": "assistant",
                        "content": pending_reply.text,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.args),
                                },
                            }
                            for tc in pending_reply.tool_calls
                        ],
                    }
                )
                messages.extend(pending_results)
        elif pending_reply.text:
            messages.append({"role": "assistant", "content": pending_reply.text})
        pending_reply = None
        pending_results = []

    for ev in events:
        if ev.kind == EventKind.MODEL_CALL:
            _flush_pending()
            raw_reply = ev.data.get("reply")
            if isinstance(raw_reply, dict):
                pending_reply = ModelReply.model_validate(raw_reply)
                pending_results = []
        elif ev.kind == EventKind.TOOL_RESULT and pending_reply is not None:
            idx = len(pending_results)
            if idx < len(pending_reply.tool_calls):
                tc = pending_reply.tool_calls[idx]
                pending_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": trim_output(str(ev.data.get("output", ""))),
                    }
                )

    _flush_pending()
    return messages


def rebuild_loop_state(
    events: Sequence[Event],
    config: AgentConfig,
    inputs: Any,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> LoopState:
    """Reconstruct `LoopState` from an event log for `resume_run`."""
    rebuilt = rebuild_run_state(events)
    if not rebuilt.run_id:
        raise ResumeError("Cannot rebuild loop state: missing run_id in event log.")

    seen_call_ids: set[str] = set()
    for ev in events:
        if ev.kind == EventKind.TOOL_CALL:
            cid = ev.data.get("id")
            if isinstance(cid, str) and cid:
                seen_call_ids.add(cid)

    changed_files: list[str] = []
    if rebuilt.last_checkpoint and isinstance(rebuilt.last_checkpoint.get("changed_files"), list):
        changed_files = [
            str(p) for p in rebuilt.last_checkpoint["changed_files"] if isinstance(p, str)
        ]

    return LoopState(
        run_id=rebuilt.run_id,
        task_id=str(getattr(inputs, "task_id", "")),
        started_at=clock(),
        messages=_rebuild_messages(events, config, inputs),
        steps=rebuilt.step,
        total_tokens=rebuilt.input_tokens + rebuilt.output_tokens,
        seen_call_ids=seen_call_ids,
        changed_files=changed_files,
        last_error=rebuilt.last_error,
    )


def resume_run(
    log_path: str | Path,
    config: AgentConfig,
    inputs: Any,
    ctx: RunContext,
    *,
    workspace: str = ".",
    git_workspace: GitWorkspace | None = None,
    check_runner: CheckRunner | None = None,
    output_models: dict[str, type[BaseModel]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    max_tokens: int = 4096,
    min_call_tokens: int = 16,
    no_progress_threshold: int = 2,
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS,
    project_id: str = "",
) -> RunResult:
    """Rebuild state from `log_path`, restore last Git checkpoint, and continue `run_agent`."""
    events = read_events(log_path)
    if not events:
        raise ResumeError(f"Cannot resume: event log is empty or missing at {log_path}.")

    rebuilt = rebuild_run_state(events)
    if rebuilt.state in {RunState.COMPLETED, RunState.FAILED, RunState.CANCELLED}:
        raise ResumeError(f"Cannot resume run in terminal state '{rebuilt.state}'.")

    if (
        git_workspace is not None
        and rebuilt.last_checkpoint is not None
        and isinstance(rebuilt.last_checkpoint.get("commit"), str)
    ):
        git_workspace.restore(rebuilt.last_checkpoint["commit"])

    state = rebuild_loop_state(events, config, inputs, clock=clock)
    return run_agent(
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
        run_id=state.run_id,
        git_workspace=git_workspace,
        protected_paths=protected_paths,
        project_id=project_id,
        initial_state=state,
    )
