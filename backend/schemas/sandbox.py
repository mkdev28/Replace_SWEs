from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from backend.schemas import CONTRACT_VERSION


class ExecResult(BaseModel):
    """Result of executing a command inside a sandbox."""

    schema_version: str = CONTRACT_VERSION
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_s: float = 0.0


@runtime_checkable
class Sandbox(Protocol):
    """Interface implemented by command execution sandboxes."""

    def start(self, workspace: str, image: str) -> None: ...

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult: ...

    def stop(self) -> None: ...


class CheckResult(BaseModel):
    """Outcome of a configured verification check (e.g. pytest, ruff)."""

    schema_version: str = CONTRACT_VERSION
    name: str
    passed: bool
    output: str
