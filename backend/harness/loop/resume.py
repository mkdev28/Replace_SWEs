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

_FILE_MUTATING_TOOLS = frozenset({"write", "edit"})
_REPLAYED_ERROR_STAGES = frozenset(
    {"nudge", "finish_validation", "finish_checks", "malformed_tool_call"}
)


class ResumeError(RuntimeError):
    """Raised when a run cannot be resumed from its event log."""


def _last_step_checkpoint(events: Sequence[Event]) -> dict[str, Any] | None:
    """Return data from the last `step_checkpoint` event, ignoring `compact`/`resume`."""
    last_cp: dict[str, Any] | None = None
    for ev in events:
        if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "step_checkpoint":
            last_cp = dict(ev.data)
    return last_cp


def _drop_from_first_mutation(events: Sequence[Event]) -> list[Event]:
    """Drop the first file-mutating turn and everything after it."""
    first_mutation_model_idx: int | None = None
    last_model_idx: int | None = None
    for idx, ev in enumerate(events):
        if ev.kind == EventKind.MODEL_CALL:
            last_model_idx = idx
        elif ev.kind in {EventKind.TOOL_CALL, EventKind.TOOL_RESULT} and (
            ev.data.get("name") in _FILE_MUTATING_TOOLS
            or ev.data.get("call") in _FILE_MUTATING_TOOLS
        ):
            first_mutation_model_idx = last_model_idx if last_model_idx is not None else idx
            break

    if first_mutation_model_idx is not None:
        return list(events[:first_mutation_model_idx])
    return list(events)


def _events_for_restored_workspace(
    events: Sequence[Event],
    *,
    has_git_workspace: bool,
) -> list[Event]:
    """Return only events whose workspace effects survive checkpoint/base restores.

    Handles multiple resumes by discarding uncheckpointed events that were rolled back
    at each earlier `resume` checkpoint as well as after the latest `step_checkpoint`.
    """
    if not has_git_workspace:
        return list(events)

    effective: list[Event] = []
    last_cp_pos: int | None = None
    for ev in events:
        if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "resume":
            if last_cp_pos is not None:
                effective = effective[: last_cp_pos + 1]
            else:
                effective = _drop_from_first_mutation(effective)
            effective.append(ev)
        elif ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "step_checkpoint":
            effective.append(ev)
            last_cp_pos = len(effective) - 1
        else:
            effective.append(ev)

    if last_cp_pos is not None:
        return effective[: last_cp_pos + 1]
    return _drop_from_first_mutation(effective)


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
        elif ev.kind == EventKind.ERROR and ev.data.get("stage") in _REPLAYED_ERROR_STAGES:
            _flush_pending()
            msg = ev.data.get("message")
            if isinstance(msg, str) and msg:
                messages.append({"role": "user", "content": msg})

    _flush_pending()
    return messages


def rebuild_loop_state(
    events: Sequence[Event],
    config: AgentConfig,
    inputs: Any,
    *,
    clock: Callable[[], float] = time.monotonic,
    has_git_workspace: bool = True,
) -> LoopState:
    """Reconstruct `LoopState` from an event log for `resume_run`."""
    rebuilt = rebuild_run_state(events)
    if not rebuilt.run_id:
        raise ResumeError("Cannot rebuild loop state: missing run_id in event log.")

    # Restore limit counters and elapsed time across the entire logged run (even post-checkpoint).
    latest_snap: dict[str, Any] = {}
    for ev in events:
        snap = ev.data.get("loop_state")
        if isinstance(snap, dict):
            latest_snap = snap

    history_events = _events_for_restored_workspace(
        events,
        has_git_workspace=has_git_workspace,
    )

    seen_call_ids: set[str] = set()
    for ev in history_events:
        if ev.kind == EventKind.TOOL_CALL:
            cid = ev.data.get("id")
            if isinstance(cid, str) and cid:
                seen_call_ids.add(cid)

    last_step_cp = _last_step_checkpoint(events)
    changed_files: list[str] = []
    if last_step_cp and isinstance(last_step_cp.get("changed_files"), list):
        changed_files = [
            str(p) for p in last_step_cp["changed_files"] if isinstance(p, str)
        ]

    steps = max(rebuilt.step, int(latest_snap.get("steps", 0) or 0))
    total_tokens = max(
        rebuilt.input_tokens + rebuilt.output_tokens,
        int(latest_snap.get("total_tokens", 0) or 0),
    )
    input_tokens = max(
        rebuilt.input_tokens,
        int(latest_snap.get("input_tokens", 0) or 0),
    )
    output_tokens = max(
        rebuilt.output_tokens,
        int(latest_snap.get("output_tokens", 0) or 0),
    )
    raw_counts = latest_snap.get("call_result_counts")
    call_result_counts = (
        {str(k): int(v) for k, v in raw_counts.items() if isinstance(k, str)}
        if isinstance(raw_counts, dict)
        else {}
    )
    elapsed_s = float(latest_snap.get("elapsed_s", 0.0) or 0.0)
    paused_seconds = float(latest_snap.get("paused_seconds", 0.0) or 0.0)
    now = clock()

    messages = _rebuild_messages(history_events, config, inputs)
    latest_progress_file: str | None = None
    for ev in events:
        if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "compact":
            pf = ev.data.get("progress_file")
            if isinstance(pf, str) and pf.strip():
                latest_progress_file = pf.strip()
    if latest_progress_file:
        pf_path = Path(latest_progress_file)
        if pf_path.is_file():
            note_text = pf_path.read_text(encoding="utf-8").strip()
            if note_text:
                insert_idx = min(2, len(messages))
                messages.insert(insert_idx, {"role": "user", "content": note_text})

    return LoopState(
        run_id=rebuilt.run_id,
        task_id=str(getattr(inputs, "task_id", "")),
        started_at=now - elapsed_s - paused_seconds,
        messages=messages,
        steps=steps,
        total_tokens=total_tokens,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        nudges=int(latest_snap.get("nudges", 0) or 0),
        consecutive_nudges=int(latest_snap.get("consecutive_nudges", 0) or 0),
        failed_finishes=int(latest_snap.get("failed_finishes", 0) or 0),
        last_error=latest_snap.get("last_error", rebuilt.last_error),
        consecutive_same_error=int(latest_snap.get("consecutive_same_error", 0) or 0),
        seen_call_ids=seen_call_ids,
        call_result_counts=call_result_counts,
        consecutive_no_progress=int(latest_snap.get("consecutive_no_progress", 0) or 0),
        changed_files=changed_files,
        paused_seconds=paused_seconds,
        total_cost_usd=max(
            getattr(rebuilt, "cost_usd", 0.0),
            float(latest_snap.get("total_cost_usd", 0.0) or 0.0),
        ),
        budget_warned=bool(latest_snap.get("budget_warned", False)),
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
    prices: Any = None,
    compaction: Any = None,
    emit_terminal: bool = True,
) -> RunResult:
    """Rebuild state from `log_path`, restore last checkpoint or base_commit, and continue."""
    events = read_events(log_path)
    if not events:
        raise ResumeError(f"Cannot resume: event log is empty or missing at {log_path}.")

    rebuilt = rebuild_run_state(events)
    if rebuilt.state in {RunState.COMPLETED, RunState.FAILED, RunState.CANCELLED}:
        raise ResumeError(f"Cannot resume run in terminal state '{rebuilt.state}'.")

    if git_workspace is not None:
        last_step_cp = _last_step_checkpoint(events)
        if last_step_cp is not None and isinstance(last_step_cp.get("commit"), str):
            git_workspace.restore(last_step_cp["commit"])
        else:
            git_workspace.restore(git_workspace.base_commit)

    state = rebuild_loop_state(
        events,
        config,
        inputs,
        clock=clock,
        has_git_workspace=git_workspace is not None,
    )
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
        prices=prices,
        compaction=compaction,
        emit_terminal=emit_terminal,
    )
