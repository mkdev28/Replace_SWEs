import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.schemas.events import Event, EventKind

EXAMPLES_DIR = Path(__file__).parent


def test_event_example_json_validates() -> None:
    raw = (EXAMPLES_DIR / "event.json").read_text(encoding="utf-8")
    event = Event.model_validate_json(raw)
    assert event.run_id == "run-001"
    assert event.step == 1
    assert event.ts == "2026-12-22T07:30:00Z"
    assert event.project_id == "proj-1"
    assert event.kind is EventKind.TOOL_CALL
    assert event.data == {"tool": "read", "args": {"path": "src/app.py"}}


@pytest.mark.parametrize("kind", list(EventKind))
def test_event_validates_all_eleven_kinds_from_json(kind: EventKind) -> None:
    payload = json.dumps(
        {
            "run_id": "run-123",
            "step": 0,
            "ts": "2026-12-22T07:30:00Z",
            "project_id": "proj-1",
            "kind": kind.value,
            "data": {"detail": "example"},
        }
    )
    event = Event.model_validate_json(payload)
    assert event.kind is kind
    assert event.run_id == "run-123"
    assert event.step == 0
    assert event.ts == "2026-12-22T07:30:00Z"
    assert event.project_id == "proj-1"
    assert event.data == {"detail": "example"}


def test_event_round_trips_json_with_default_data() -> None:
    payload = json.dumps(
        {
            "run_id": "run-456",
            "step": 3,
            "ts": "2026-12-22T08:00:00Z",
            "project_id": "proj-2",
            "kind": "done",
        }
    )
    event = Event.model_validate_json(payload)
    assert event.data == {}
    reloaded = Event.model_validate_json(event.model_dump_json())
    assert reloaded == event


def test_event_rejects_negative_step() -> None:
    payload = json.dumps(
        {
            "run_id": "run-123",
            "step": -1,
            "ts": "2026-12-22T07:30:00Z",
            "project_id": "proj-1",
            "kind": "error",
        }
    )
    with pytest.raises(ValidationError):
        Event.model_validate_json(payload)


def test_event_rejects_unknown_kind() -> None:
    payload = json.dumps(
        {
            "run_id": "run-123",
            "step": 1,
            "ts": "2026-12-22T07:30:00Z",
            "project_id": "proj-1",
            "kind": "not_a_real_kind",
        }
    )
    with pytest.raises(ValidationError):
        Event.model_validate_json(payload)


def test_event_rejects_empty_ts() -> None:
    payload = json.dumps(
        {
            "run_id": "run-123",
            "step": 1,
            "ts": "",
            "project_id": "proj-1",
            "kind": "error",
        }
    )
    with pytest.raises(ValidationError):
        Event.model_validate_json(payload)
