from dataclasses import fields

from backend.harness.memory.fake import FakeMemoryStore
from backend.schemas.memory import MemoryItem, MemoryStore
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext


class _FakeAdapter:
    def call(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        return ModelReply(text="ok", usage=Usage(input_tokens=1, output_tokens=1))


class _FakePolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


def test_memory_item_and_store_protocol() -> None:
    item = MemoryItem(text="Use pytest -q")
    assert item.source_run_id == ""

    store = FakeMemoryStore()
    assert isinstance(store, MemoryStore)


def test_run_context_memory_is_last_field_and_defaults_to_none() -> None:
    ctx_fields = [f.name for f in fields(RunContext)]
    assert ctx_fields[-1] == "memory"

    ctx_without = RunContext(model=_FakeAdapter(), tools={}, policy=_FakePolicy())
    assert ctx_without.memory is None

    store = FakeMemoryStore()
    ctx_with = RunContext(
        model=_FakeAdapter(),
        tools={},
        policy=_FakePolicy(),
        memory=store,
    )
    assert ctx_with.memory is store
