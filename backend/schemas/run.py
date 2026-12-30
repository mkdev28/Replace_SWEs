from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from backend.schemas import CONTRACT_VERSION
from backend.schemas.config import AgentConfig
from backend.schemas.memory import MemoryStore
from backend.schemas.model import ModelAdapter
from backend.schemas.policy import Policy
from backend.schemas.sandbox import Sandbox

TerminalRunStatus = Literal["done", "blocked", "failed"]


class RunResult(BaseModel):
    """Outcome returned by run_agent when a run finishes or stops (ADR-B002)."""

    schema_version: str = CONTRACT_VERSION
    task_id: str
    status: TerminalRunStatus
    branch: str = ""
    commit: str | None = None
    changed_files: list[str] = Field(default_factory=list)
    summary: str = ""
    tokens_used: int = 0
    run_id: str
    reason: str = ""


@dataclass
class RunContext:
    """Injected runtime dependencies for a single agent run (ADR-B002)."""

    model: ModelAdapter
    tools: Any
    policy: Policy
    sandbox: Sandbox | None = None
    events: Any = None
    approvals: Any = None
    memory: MemoryStore | None = None


@runtime_checkable
class RunAgentFn(Protocol):
    """Callable contract for running a single agent loop (H5.1, ADR-B002)."""

    def __call__(
        self,
        config: AgentConfig,
        inputs: BaseModel,
        ctx: RunContext,
    ) -> RunResult: ...
