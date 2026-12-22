from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from backend.schemas.model import ToolCall


class Decision(BaseModel):
    """Policy decision for a proposed tool call."""

    action: Literal["allow", "ask", "deny"]
    reason: str = ""


@runtime_checkable
class Policy(Protocol):
    """Interface implemented by permission policies."""

    def check(self, agent: str, call: ToolCall) -> Decision: ...
