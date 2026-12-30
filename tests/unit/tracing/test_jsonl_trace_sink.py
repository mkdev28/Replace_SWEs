from __future__ import annotations

import json
from pathlib import Path

from backend.harness.tracing import (
    InMemoryTraceSink,
    JsonlTraceSink,
    LangfuseTracer,
    TracingConfig,
)
from backend.schemas.events import Event, EventKind


def test_jsonl_trace_sink_writes_scrubbed_trace_and_spans_with_cost(
    tmp_path: Path,
) -> None:
    trace_path = tmp_path / "run.trace.jsonl"
    memory_sink = InMemoryTraceSink()
    sink = JsonlTraceSink(trace_path, secondary=memory_sink)
    tracer = LangfuseTracer(TracingConfig(usd_to_inr=95.0), sink=sink)

    assert tracer.start_run(
        run_id="r1",
        project_id="p1",
        task_id="t1",
        agent="developer",
        model="openai/gpt-oss-20b",
        metadata={"api_key": "gsk_super_secret"},
    )
    tracer.record_event(
        Event(
            run_id="r1",
            step=1,
            ts="2026-12-30T00:00:00+00:00",
            project_id="p1",
            kind=EventKind.MODEL_CALL,
            data={
                "model": "openai/gpt-oss-20b",
                "input_tokens": 100,
                "output_tokens": 20,
                "cost_usd": 0.001,
            },
        )
    )
    tracer.flush()

    assert trace_path.is_file()
    lines = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0]["record_type"] == "trace"
    assert "gsk_super_secret" not in trace_path.read_text(encoding="utf-8")
    assert lines[1]["record_type"] == "span"
    assert lines[1]["cost_usd"] == 0.001
    assert lines[1]["cost_inr"] == 0.095
    assert memory_sink.flushed == 1
