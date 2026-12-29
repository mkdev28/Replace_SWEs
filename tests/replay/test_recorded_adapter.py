from pathlib import Path

import pytest

from backend.harness.adapters import (
    FakeModelAdapter,
    RecordedModelAdapter,
    RecordingModelAdapter,
    ReplayExhaustedError,
)
from backend.harness.events.jsonl import JsonlEventLogger
from backend.schemas.events import EventKind
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage


def _sample_replies() -> list[ModelReply]:
    return [
        ModelReply(
            text="Reading file first.",
            tool_calls=[ToolCall(id="tc1", name="read", args={"path": "app.py"})],
            usage=Usage(input_tokens=25, output_tokens=10, cost_usd=0.001),
            stop_reason="tool_calls",
        ),
        ModelReply(
            text="Done.",
            tool_calls=[ToolCall(id="tc2", name="finish", args={"summary": "ok"})],
            usage=Usage(input_tokens=30, output_tokens=12, cost_usd=0.002),
            stop_reason="tool_calls",
        ),
    ]


def test_recording_and_replaying_from_cassette(tmp_path: Path) -> None:
    cassette = tmp_path / "cassettes" / "run1.jsonl"
    inner = FakeModelAdapter(_sample_replies())
    recorder = RecordingModelAdapter(inner, cassette)
    assert isinstance(recorder, ModelAdapter)

    first = recorder.call(
        [{"role": "user", "content": "hi"}],
        [],
        model="fake-model",
        max_tokens=256,
    )
    second = recorder.call(
        [{"role": "user", "content": "next"}],
        [],
        model="fake-model",
        max_tokens=256,
    )

    assert cassette.exists()
    replayer = RecordedModelAdapter.from_file(cassette)
    assert isinstance(replayer, ModelAdapter)
    assert replayer.remaining == 2

    assert replayer.call([{"role": "user", "content": "different"}], [], model="x", max_tokens=128) == first
    assert replayer.call([], [], model="x", max_tokens=128) == second
    assert replayer.remaining == 0
    assert len(replayer.calls) == 2

    with pytest.raises(ReplayExhaustedError):
        replayer.call([], [], model="x", max_tokens=128)


def test_recorded_adapter_from_event_log(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_rec_1", project_id="proj_1")
    replies = _sample_replies()

    logger.emit(EventKind.SESSION_STARTED, {"step": 0, "agent": "developer"})
    for idx, reply in enumerate(replies, start=1):
        logger.emit(
            EventKind.MODEL_CALL,
            {
                "step": idx,
                "model": "fake-model",
                "input_tokens": reply.usage.input_tokens,
                "output_tokens": reply.usage.output_tokens,
                "cost_usd": reply.usage.cost_usd,
                "reply": reply.model_dump(mode="json"),
            },
            step=idx,
        )
    logger.emit(EventKind.DONE, {"status": "completed"})

    replayer = RecordedModelAdapter.from_event_log(log_path)
    assert replayer.remaining == 2
    assert replayer.call([], [], model="fake-model", max_tokens=100) == replies[0]
    assert replayer.call([], [], model="fake-model", max_tokens=100) == replies[1]


def test_recorded_adapter_missing_reply_payload_raises(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_bad", project_id="proj_1")
    logger.emit(EventKind.MODEL_CALL, {"step": 1, "model": "fake-model"}, step=1)

    with pytest.raises(ValueError, match="missing the full 'reply' payload"):
        RecordedModelAdapter.from_event_log(log_path)
