from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from backend.schemas.model import Usage

TerminalRunStatus = Literal["completed", "suspended", "failed", "cancelled"]


class RunResult(BaseModel):
    """Outcome returned by run_agent when a run finishes or stops."""

    run_id: str
    status: TerminalRunStatus
    output: dict[str, Any] | None = None
    usage: Usage
    steps: int = 0
    reason: str = ""


@runtime_checkable
class RunAgentFn(Protocol):
    """Callable contract for running a single agent loop (H5.1)."""

    def __call__(
        self,
        config: Any,
        inputs: dict[str, Any],
        ctx: Any,
    ) -> RunResult: ...
