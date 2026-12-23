from pathlib import Path

from backend.harness.events import JsonlEventLogger, read_events
from backend.schemas.events import EventKind


def test_jsonl_logger_writes_and_reads_events(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "run_1.jsonl"
    logger = JsonlEventLogger(
        log_path,
        run_id="run_1",
        project_id="proj_a",
        now_fn=lambda: "2026-12-23T00:00:00+00:00",
    )

    e1 = logger.emit(EventKind.SESSION_STARTED, {"task": "fix bug"})
    e2 = logger.emit("model_call", {"step": 1})
    e3 = logger.emit("tool_result", {"call": "read", "ok": True})
    e4 = logger.emit(EventKind.DONE, {"status": "done"}, step=2)

    assert e1.step == 0
    assert e2.step == 1
    assert e3.step == 1
    assert e4.step == 2
    assert log_path.exists()

    loaded = read_events(log_path)
    assert [e.kind for e in loaded] == [
        EventKind.SESSION_STARTED,
        EventKind.MODEL_CALL,
        EventKind.TOOL_RESULT,
        EventKind.DONE,
    ]
    assert loaded[0].project_id == "proj_a"
    assert loaded[2].data == {"call": "read", "ok": True}


def test_read_events_returns_empty_for_missing_file(tmp_path: Path) -> None:
    assert read_events(tmp_path / "missing.jsonl") == []
