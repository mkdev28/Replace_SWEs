from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas import CONTRACT_VERSION


class EventKind(StrEnum):
    """Append-only event kinds for a harness run (H5.7)."""

    SESSION_STARTED = "session_started"
    MODEL_CALL = "model_call"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    PERMISSION_ASKED = "permission_asked"
    PERMISSION_DECIDED = "permission_decided"
    CHECKPOINT = "checkpoint"
    LIMIT = "limit"
    BUDGET_WARNING = "budget_warning"
    DONE = "done"
    ERROR = "error"


class Event(BaseModel):
    """Single event record stored in the run's JSONL log / Postgres table (H5.7)."""

    schema_version: str = CONTRACT_VERSION
    run_id: str = Field(min_length=1)
    step: int = Field(ge=0)
    ts: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    kind: EventKind
    data: dict[str, Any] = Field(default_factory=dict)
