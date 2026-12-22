import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.schemas.state import (
    ALLOWED_TRANSITIONS,
    RunState,
    StateTransition,
    is_valid_transition,
)

EXAMPLES_DIR = Path(__file__).parent


def test_state_transition_example_json_validates() -> None:
    raw = (EXAMPLES_DIR / "state_transition.json").read_text(encoding="utf-8")
    transition = StateTransition.model_validate_json(raw)
    assert transition.from_state is RunState.RUNNING
    assert transition.to_state is RunState.WAITING_FOR_TOOL


def test_all_nine_states_have_transition_entries() -> None:
    assert set(ALLOWED_TRANSITIONS.keys()) == set(RunState)


@pytest.mark.parametrize(
    ("from_state", "to_state"),
    [
        (from_state, to_state)
        for from_state, targets in ALLOWED_TRANSITIONS.items()
        for to_state in targets
    ],
)
def test_allowed_transitions_validate_from_json(
    from_state: RunState, to_state: RunState
) -> None:
    payload = json.dumps({"from_state": from_state.value, "to_state": to_state.value})
    transition = StateTransition.model_validate_json(payload)
    assert transition.from_state is from_state
    assert transition.to_state is to_state
    assert is_valid_transition(from_state, to_state)


@pytest.mark.parametrize(
    ("from_state", "to_state"),
    [
        ("pending", "completed"),
        ("pending", "waiting_for_tool"),
        ("waiting_for_tool", "cancelled"),
        ("waiting_for_approval", "failed"),
        ("retrying", "cancelled"),
        ("completed", "running"),
        ("failed", "running"),
        ("cancelled", "pending"),
    ],
)
def test_disallowed_transitions_raise_validation_error(
    from_state: str, to_state: str
) -> None:
    payload = json.dumps({"from_state": from_state, "to_state": to_state})
    with pytest.raises(ValidationError):
        StateTransition.model_validate_json(payload)


def test_unknown_state_raises_validation_error() -> None:
    payload = json.dumps({"from_state": "unknown", "to_state": "running"})
    with pytest.raises(ValidationError):
        StateTransition.model_validate_json(payload)
