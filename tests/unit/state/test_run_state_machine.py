import pytest

from backend.harness.state import (
    ALLOWED_RUN_TRANSITIONS,
    InvalidTransitionError,
    RunStateMachine,
    rebuild_run_state,
)
from backend.schemas.events import Event, EventKind
from backend.schemas.state import RunState


def test_allowed_transitions_and_retrying_to_suspended() -> None:
    sm = RunStateMachine()
    assert sm.state == RunState.PENDING

    sm.transition(RunState.RUNNING, reason="start")
    sm.transition(RunState.WAITING_FOR_TOOL, reason="read")
    sm.transition(RunState.RUNNING, reason="tool_done")
    sm.transition(RunState.WAITING_FOR_APPROVAL, reason="git push")
    sm.transition(RunState.RUNNING, reason="approved")
    sm.transition(RunState.RETRYING, reason="rate_limit")
    # Known-gap #9: retrying -> suspended is allowed
    assert RunState.SUSPENDED in ALLOWED_RUN_TRANSITIONS[RunState.RETRYING]
    sm.transition(RunState.SUSPENDED, reason="cap_hit")
    sm.transition(RunState.RUNNING, reason="resumed")
    sm.transition(RunState.COMPLETED, reason="finish")

    assert sm.state == RunState.COMPLETED
    assert len(sm.history) == 9


@pytest.mark.parametrize(
    ("start", "target"),
    [
        (RunState.PENDING, RunState.COMPLETED),
        (RunState.PENDING, RunState.WAITING_FOR_TOOL),
        (RunState.WAITING_FOR_TOOL, RunState.CANCELLED),
        (RunState.WAITING_FOR_APPROVAL, RunState.FAILED),
        (RunState.COMPLETED, RunState.RUNNING),
        (RunState.FAILED, RunState.RUNNING),
        (RunState.CANCELLED, RunState.PENDING),
    ],
)
def test_illegal_transitions_rejected(start: RunState, target: RunState) -> None:
    sm = RunStateMachine(initial_state=start)
    assert sm.can_transition(target) is False
    with pytest.raises(InvalidTransitionError):
        sm.transition(target)
    assert sm.state == start


def _ev(ev_step: int, kind: EventKind, **data: object) -> Event:
    return Event(
        run_id="run_1",
        step=ev_step,
        ts="2026-12-25T00:00:00Z",
        project_id="proj_1",
        kind=kind,
        data=dict(data),
    )


def test_rebuild_run_state_from_events() -> None:
    events = [
        _ev(0, EventKind.SESSION_STARTED, agent="developer"),
        _ev(1, EventKind.MODEL_CALL, input_tokens=100, output_tokens=20, cost_usd=0.001),
        _ev(1, EventKind.TOOL_CALL, id="c1", name="write"),
        _ev(1, EventKind.TOOL_RESULT, call="write", ok=True),
        _ev(1, EventKind.CHECKPOINT, commit="abc123", step=1),
        _ev(2, EventKind.BUDGET_WARNING, ratio=0.8),
        _ev(2, EventKind.MODEL_CALL, input_tokens=50, output_tokens=10, cost_usd=0.0005),
        _ev(2, EventKind.DONE, status="completed"),
    ]

    rebuilt = rebuild_run_state(events)
    assert rebuilt.run_id == "run_1"
    assert rebuilt.project_id == "proj_1"
    assert rebuilt.state == RunState.COMPLETED
    assert rebuilt.step == 2
    assert rebuilt.input_tokens == 150
    assert rebuilt.output_tokens == 30
    assert rebuilt.cost_usd == pytest.approx(0.0015)
    assert rebuilt.last_checkpoint == {"commit": "abc123", "step": 1}
    assert rebuilt.budget_warnings == 1
    assert rebuilt.event_count == 8


def test_rebuild_run_state_limit_suspends_and_fatal_error_fails() -> None:
    limited = rebuild_run_state(
        [
            _ev(0, EventKind.SESSION_STARTED),
            _ev(1, EventKind.MODEL_CALL, input_tokens=10, output_tokens=5, cost_usd=0.0),
            _ev(1, EventKind.LIMIT, reason="max_steps"),
        ]
    )
    assert limited.state == RunState.SUSPENDED
    assert limited.last_error == "max_steps"

    failed = rebuild_run_state(
        [
            _ev(0, EventKind.SESSION_STARTED),
            _ev(1, EventKind.ERROR, error="tool_crash", fatal=True),
        ]
    )
    assert failed.state == RunState.FAILED
    assert failed.last_error == "tool_crash"
