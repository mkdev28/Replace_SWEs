from enum import StrEnum

from pydantic import BaseModel, model_validator


class RunState(StrEnum):
    """Lifecycle states for a harness run (H5.7)."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_TOOL = "waiting_for_tool"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    RETRYING = "retrying"
    SUSPENDED = "suspended"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


ALLOWED_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    RunState.PENDING: frozenset({RunState.RUNNING, RunState.CANCELLED}),
    RunState.RUNNING: frozenset(
        {
            RunState.WAITING_FOR_TOOL,
            RunState.WAITING_FOR_APPROVAL,
            RunState.RETRYING,
            RunState.SUSPENDED,
            RunState.COMPLETED,
            RunState.FAILED,
            RunState.CANCELLED,
        }
    ),
    RunState.WAITING_FOR_TOOL: frozenset({RunState.RUNNING, RunState.FAILED}),
    RunState.WAITING_FOR_APPROVAL: frozenset({RunState.RUNNING, RunState.CANCELLED}),
    RunState.RETRYING: frozenset({RunState.RUNNING, RunState.FAILED}),
    RunState.SUSPENDED: frozenset({RunState.RUNNING, RunState.CANCELLED}),
    RunState.COMPLETED: frozenset(),
    RunState.FAILED: frozenset(),
    RunState.CANCELLED: frozenset(),
}


def is_valid_transition(from_state: RunState, to_state: RunState) -> bool:
    """Return True if transitioning from `from_state` to `to_state` is allowed by H5.7."""
    return to_state in ALLOWED_TRANSITIONS[from_state]


class StateTransition(BaseModel):
    """Validated transition between two run states."""

    from_state: RunState
    to_state: RunState

    @model_validator(mode="after")
    def check_transition_allowed(self) -> "StateTransition":
        if not is_valid_transition(self.from_state, self.to_state):
            raise ValueError(
                f"Invalid run state transition: {self.from_state} -> {self.to_state}"
            )
        return self
