from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from backend.schemas.model import ModelReply

ScriptEntry = (
    ModelReply
    | Exception
    | Callable[[list[dict[str, Any]], list[dict[str, Any]], str, int, float], ModelReply]
)


@dataclass(frozen=True)
class RecordedCall:
    """Captured arguments from a single FakeModelAdapter.call invocation."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    model: str
    max_tokens: int
    temperature: float


class FakeModelAdapter:
    """Deterministic scripted ModelAdapter for unit and integration tests."""

    def __init__(self, responses: Iterable[ScriptEntry]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.calls: list[RecordedCall] = []

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        self.calls.append(
            RecordedCall(
                messages=[dict(m) for m in messages],
                tools=[dict(t) for t in tools],
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )
        if self._index >= len(self._responses):
            raise RuntimeError("FakeModelAdapter has no more scripted replies")
        entry = self._responses[self._index]
        self._index += 1
        if isinstance(entry, Exception):
            raise entry
        if callable(entry):
            return entry(messages, tools, model, max_tokens, temperature)
        return entry
