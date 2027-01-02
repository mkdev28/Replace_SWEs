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


def test_jsonl_logger_repairs_partial_trailing_line_before_append(tmp_path: Path) -> None:
    log_path = tmp_path / "partial.jsonl"
    first_logger = JsonlEventLogger(
        log_path,
        run_id="run_p",
        project_id="proj_p",
        now_fn=lambda: "2026-12-31T00:00:00+00:00",
    )
    first_logger.emit(EventKind.SESSION_STARTED, {"task": "t1"})

    # Simulate crash mid-write leaving an incomplete JSON line with no newline.
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write('{"run_id": "run_p", "kind": "model_ca')

    second_logger = JsonlEventLogger(
        log_path,
        run_id="run_p",
        project_id="proj_p",
        now_fn=lambda: "2026-12-31T00:00:01+00:00",
    )
    second_logger.emit(EventKind.DONE, {"status": "done"}, step=1)

    loaded = read_events(log_path)
    assert [e.kind for e in loaded] == [EventKind.SESSION_STARTED, EventKind.DONE]
    assert loaded[1].data == {"status": "done"}
    raw_lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 2


def test_jsonl_logger_separates_valid_trailing_line_without_newline(tmp_path: Path) -> None:
    log_path = tmp_path / "no_nl.jsonl"
    first_logger = JsonlEventLogger(
        log_path,
        run_id="run_nl",
        project_id="proj_p",
        now_fn=lambda: "2026-12-31T00:00:00+00:00",
    )
    ev = first_logger.emit(EventKind.SESSION_STARTED, {"task": "t1"})
    log_path.write_text(ev.model_dump_json(), encoding="utf-8")  # strip trailing newline

    second_logger = JsonlEventLogger(
        log_path,
        run_id="run_nl",
        project_id="proj_p",
        now_fn=lambda: "2026-12-31T00:00:01+00:00",
    )
    second_logger.emit(EventKind.DONE, {"status": "done"}, step=1)

    loaded = read_events(log_path)
    assert [e.kind for e in loaded] == [EventKind.SESSION_STARTED, EventKind.DONE]
