from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.harness.adapters.fake import RecordedCall
from backend.harness.events.jsonl import read_events
from backend.schemas.events import Event, EventKind
from backend.schemas.model import ModelAdapter, ModelReply


class ReplayExhaustedError(RuntimeError):
    """Raised when RecordedModelAdapter has no more saved replies to replay."""


class CassetteEntry(BaseModel):
    """Single recorded model exchange stored in a JSONL cassette file."""

    step: int = Field(ge=1)
    model: str
    reply: ModelReply


def extract_replies_from_events(events: Sequence[Event]) -> list[ModelReply]:
    """Extract ordered ModelReply payloads from `model_call` events."""
    replies: list[ModelReply] = []
    for ev in events:
        if ev.kind != EventKind.MODEL_CALL:
            continue
        if "reply" not in ev.data:
            raise ValueError(
                f"model_call event at step {ev.step} (run_id={ev.run_id}) "
                "is missing the full 'reply' payload required for replay"
            )
        replies.append(ModelReply.model_validate(ev.data["reply"]))
    return replies


class RecordingModelAdapter:
    """ModelAdapter wrapper that saves every real ModelReply to a JSONL cassette."""

    def __init__(self, inner: ModelAdapter, cassette_path: Path | str) -> None:
        self._inner = inner
        self.cassette_path = Path(cassette_path)
        self._step = 0

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        reply = self._inner.call(
            messages,
            tools,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._step += 1
        entry = CassetteEntry(step=self._step, model=model, reply=reply)
        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cassette_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")
            fh.flush()
        return reply


class RecordedModelAdapter:
    """Deterministic ModelAdapter that replays saved ModelReply responses."""

    def __init__(self, replies: Iterable[ModelReply]) -> None:
        self._replies = list(replies)
        self._index = 0
        self.calls: list[RecordedCall] = []

    @property
    def remaining(self) -> int:
        """Number of unconsumed replies remaining."""
        return len(self._replies) - self._index

    @classmethod
    def from_file(cls, path: Path | str) -> "RecordedModelAdapter":
        """Load saved replies from a JSONL cassette written by RecordingModelAdapter."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Cassette file not found: {target}")
        replies: list[ModelReply] = []
        with target.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                entry = CassetteEntry.model_validate_json(line)
                replies.append(entry.reply)
        return cls(replies)

    @classmethod
    def from_events(cls, events: Sequence[Event]) -> "RecordedModelAdapter":
        """Build a RecordedModelAdapter from an in-memory sequence of Events."""
        return cls(extract_replies_from_events(events))

    @classmethod
    def from_event_log(cls, path: Path | str) -> "RecordedModelAdapter":
        """Build a RecordedModelAdapter from a run's JSONL event log."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Event log not found: {target}")
        return cls.from_events(read_events(target))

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
        if self._index >= len(self._replies):
            raise ReplayExhaustedError(
                f"RecordedModelAdapter exhausted after {len(self._replies)} replies"
            )
        reply = self._replies[self._index]
        self._index += 1
        return reply
