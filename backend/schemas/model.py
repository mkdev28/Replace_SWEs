from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from backend.schemas import CONTRACT_VERSION


class ToolCall(BaseModel):
    """A single tool invocation requested by a model."""

    schema_version: str = CONTRACT_VERSION
    id: str
    name: str
    args: dict[str, Any]


class Usage(BaseModel):
    """Token counts and cost for a model call or run."""

    schema_version: str = CONTRACT_VERSION
    input_tokens: int
    output_tokens: int
    cost_usd: float = 0.0


class ModelReply(BaseModel):
    """Normalized response returned by a ModelAdapter."""

    schema_version: str = CONTRACT_VERSION
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage
    stop_reason: str = ""


@runtime_checkable
class ModelAdapter(Protocol):
    """Interface implemented by all model adapters (real, fake, recorded)."""

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply: ...
