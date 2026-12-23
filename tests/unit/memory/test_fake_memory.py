from backend.harness.memory.fake import FakeMemoryStore
from backend.schemas.memory import MemoryItem, MemoryStore


def test_fake_memory_add_and_search() -> None:
    store = FakeMemoryStore()
    assert isinstance(store, MemoryStore)

    store.add("proj_a", MemoryItem(text="Fix pagination off-by-one", source_run_id="run_1"))
    store.add("proj_a", MemoryItem(text="Add ruff check in CI", source_run_id="run_2"))
    store.add("proj_a", MemoryItem(text="Pagination tests pass", source_run_id="run_3"))

    hits = store.search("proj_a", "pagination", limit=1)
    assert len(hits) == 1
    assert hits[0].source_run_id == "run_1"

    all_hits = store.search("proj_a", "pagination", limit=5)
    assert [h.source_run_id for h in all_hits] == ["run_1", "run_3"]


def test_fake_memory_isolates_projects() -> None:
    store = FakeMemoryStore()
    store.add("proj_a", MemoryItem(text="secret token in alpha", source_run_id="r1"))
    store.add("proj_b", MemoryItem(text="beta config note", source_run_id="r2"))

    assert store.search("proj_b", "alpha") == []
    assert [m.text for m in store.search("proj_a", "alpha")] == ["secret token in alpha"]
