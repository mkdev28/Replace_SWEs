from backend.schemas.memory import MemoryItem


class FakeMemoryStore:
    """In-memory, project-isolated MemoryStore for tests and local runs."""

    def __init__(self) -> None:
        self._items: dict[str, list[MemoryItem]] = {}

    def add(self, project_id: str, item: MemoryItem) -> None:
        self._items.setdefault(project_id, []).append(item)

    def search(self, project_id: str, query: str, limit: int = 5) -> list[MemoryItem]:
        entries = self._items.get(project_id, [])
        terms = [t for t in query.lower().split() if t]
        if not terms:
            return list(entries[:limit])
        matches = [
            item
            for item in entries
            if all(term in item.text.lower() for term in terms)
        ]
        return matches[:limit]
