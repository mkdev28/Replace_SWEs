from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class MemoryItem(BaseModel):
    """A single memory entry stored for a project."""

    text: str
    source_run_id: str = ""


@runtime_checkable
class MemoryStore(Protocol):
    """Project-scoped memory store interface."""

    def add(self, project_id: str, item: MemoryItem) -> None: ...

    def search(self, project_id: str, query: str, limit: int = 5) -> list[MemoryItem]: ...
