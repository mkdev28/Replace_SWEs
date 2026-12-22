from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class ToolResult(BaseModel):
    """Normalized outcome returned by executing a tool."""

    ok: bool
    output: str


@runtime_checkable
class Tool(Protocol):
    """Interface implemented by all harness tools."""

    name: str
    description: str
    input_model: type[BaseModel]

    def run(self, args: BaseModel, workspace: str) -> ToolResult: ...
