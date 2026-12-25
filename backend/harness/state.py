from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from backend.schemas.events import Event, EventKind
from backend.schemas.state import ALLOWED_TRANSITIONS, RunState

# Known-gap #9: allow retrying -> suspended without mutating shared backend/schemas/state.py.
ALLOWED_RUN_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    **ALLOWED_TRANSITIONS,
    RunState.RETRYING: ALLOWED_TRANSITIONS[RunState.RETRYING] | frozenset({RunState.SUSPENDED}),
}


class InvalidTransitionError(ValueError):
    """Raised when a run state transition violates the H5.7 transition table."""


class TransitionRecord(BaseModel):
    """Single recorded state transition."""

    from_state: RunState
    to_state: RunState
    reason: str = ""


class RebuiltRunState(BaseModel):
    """Run lifecycle state reconstructed from an append-only event log (H5.7)."""

    run_id: str | None = None
    project_id: str | None = None
    state: RunState = RunState.PENDING
    step: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    last_checkpoint: dict[str, Any] | None = None
    last_error: str | None = None
    budget_warnings: int = 0
    event_count: int = 0


class RunStateMachine:
    """Checked run-lifecycle state machine enforcing H5.7 + known-gap #9."""

    def __init__(self, initial_state: RunState = RunState.PENDING) -> None:
        self._state = initial_state
        self._history: list[TransitionRecord] = []

    @property
    def state(self) -> RunState:
        return self._state

    @property
    def history(self) -> tuple[TransitionRecord, ...]:
        return tuple(self._history)

    def can_transition(self, to_state: RunState) -> bool:
        """Return True if transitioning from the current state to `to_state` is valid."""
        return to_state in ALLOWED_RUN_TRANSITIONS[self._state]

    def transition(self, to_state: RunState, *, reason: str = "") -> RunState:
        """Transition to `to_state` or raise `InvalidTransitionError`."""
        if not self.can_transition(to_state):
            raise InvalidTransitionError(
                f"Invalid run state transition: {self._state} -> {to_state}"
            )
        prev = self._state
        self._state = to_state
        self._history.append(
            TransitionRecord(from_state=prev, to_state=to_state, reason=reason)
        )
        return self._state


def _ensure_running(sm: RunStateMachine) -> None:
    if sm.state == RunState.PENDING:
        sm.transition(RunState.RUNNING, reason="implicit_start")
    elif sm.state in {
        RunState.WAITING_FOR_TOOL,
        RunState.WAITING_FOR_APPROVAL,
        RunState.RETRYING,
        RunState.SUSPENDED,
    }:
        sm.transition(RunState.RUNNING, reason="resume_running")


def rebuild_run_state(events: Sequence[Event]) -> RebuiltRunState:
    """Reconstruct `RebuiltRunState` by replaying an ordered sequence of `Event`s."""
    sm = RunStateMachine(RunState.PENDING)
    run_id: str | None = None
    project_id: str | None = None
    step = 0
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    last_checkpoint: dict[str, Any] | None = None
    last_error: str | None = None
    budget_warnings = 0

    for ev in events:
        if run_id is None:
            run_id = ev.run_id
        if project_id is None:
            project_id = ev.project_id
        step = max(step, ev.step)

        if ev.kind == EventKind.SESSION_STARTED:
            if sm.state == RunState.PENDING:
                sm.transition(RunState.RUNNING, reason="session_started")
        elif ev.kind == EventKind.MODEL_CALL:
            _ensure_running(sm)
            input_tokens += int(ev.data.get("input_tokens", 0) or 0)
            output_tokens += int(ev.data.get("output_tokens", 0) or 0)
            cost_usd += float(ev.data.get("cost_usd", 0.0) or 0.0)
        elif ev.kind == EventKind.TOOL_CALL:
            _ensure_running(sm)
            sm.transition(RunState.WAITING_FOR_TOOL, reason=str(ev.data.get("name", "tool_call")))
        elif ev.kind == EventKind.TOOL_RESULT:
            if sm.state == RunState.WAITING_FOR_TOOL:
                sm.transition(RunState.RUNNING, reason="tool_result")
        elif ev.kind == EventKind.PERMISSION_ASKED:
            _ensure_running(sm)
            sm.transition(RunState.WAITING_FOR_APPROVAL, reason="permission_asked")
        elif ev.kind == EventKind.PERMISSION_DECIDED:
            if sm.state == RunState.WAITING_FOR_APPROVAL:
                if ev.data.get("cancelled"):
                    sm.transition(RunState.CANCELLED, reason="permission_cancelled")
                else:
                    sm.transition(RunState.RUNNING, reason="permission_decided")
        elif ev.kind == EventKind.CHECKPOINT:
            last_checkpoint = dict(ev.data)
        elif ev.kind == EventKind.LIMIT:
            _ensure_running(sm)
            reason = str(ev.data.get("reason", "limit_reached"))
            last_error = reason
            if sm.state in {RunState.RUNNING, RunState.RETRYING}:
                sm.transition(RunState.SUSPENDED, reason=reason)
        elif ev.kind == EventKind.BUDGET_WARNING:
            budget_warnings += 1
        elif ev.kind == EventKind.DONE:
            _ensure_running(sm)
            status = str(ev.data.get("status", "completed"))
            if status == "cancelled":
                sm.transition(RunState.CANCELLED, reason="done_cancelled")
            elif status == "failed":
                sm.transition(RunState.FAILED, reason="done_failed")
            else:
                sm.transition(RunState.COMPLETED, reason="done")
        elif ev.kind == EventKind.ERROR:
            err = ev.data.get("error") or ev.data.get("reason")
            if isinstance(err, str) and err:
                last_error = err
            if ev.data.get("fatal") is True and sm.state in {
                RunState.RUNNING,
                RunState.WAITING_FOR_TOOL,
                RunState.RETRYING,
            }:
                sm.transition(RunState.FAILED, reason=last_error or "fatal_error")

    return RebuiltRunState(
        run_id=run_id,
        project_id=project_id,
        state=sm.state,
        step=step,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=round(cost_usd, 8),
        last_checkpoint=last_checkpoint,
        last_error=last_error,
        budget_warnings=budget_warnings,
        event_count=len(events),
    )
