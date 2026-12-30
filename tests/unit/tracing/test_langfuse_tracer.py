import json

from backend.harness.policy import REDACTED
from backend.harness.tracing import InMemoryTraceSink, LangfuseTracer, TracingConfig
from backend.schemas.events import Event, EventKind


def _ev(run_id: str, step: int, kind: EventKind, **data: object) -> Event:
    return Event(
        run_id=run_id,
        step=step,
        ts="2026-12-30T00:00:00Z",
        project_id="proj_1",
        kind=kind,
        data=dict(data),
    )


def test_planted_secret_never_leaves_tracer() -> None:
    sink = InMemoryTraceSink()
    tracer = LangfuseTracer(TracingConfig(sample_rate=1.0, usd_to_inr=85.0), sink=sink)

    planted_secrets = [
        "gsk_planted_secret_1234567890",
        "sk-proj-planted_openai_secret_999",
        "tok_bearer_planted_987654321",
        "my_super_secret_env_val",
        "MIIEowIBAAKCAQEA_planted_key",
    ]

    assert tracer.start_run(
        run_id="run_trace_1",
        project_id="proj_1",
        task_id="fix-url-join-008",
        agent="developer",
        model="cheap-coder",
        metadata={"api_key": planted_secrets[3], "note": f"Bearer {planted_secrets[2]}"},
    )

    tracer.record_event(
        _ev(
            "run_trace_1",
            1,
            EventKind.MODEL_CALL,
            model="cheap-coder",
            input_tokens=100,
            output_tokens=20,
            cost_usd=0.01,
            text=f"Using key {planted_secrets[0]}",
            reply={
                "text": f"sk={planted_secrets[1]}",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "run",
                        "args": {"cmd": ["pytest"], "api_key": planted_secrets[3]},
                    }
                ],
            },
        )
    )
    tracer.record_event(
        _ev(
            "run_trace_1",
            1,
            EventKind.TOOL_RESULT,
            call="read",
            ok=True,
            output=(
                f"GROQ_API_KEY={planted_secrets[0]}\n"
                f"-----BEGIN RSA PRIVATE KEY-----\n{planted_secrets[4]}\n-----END RSA PRIVATE KEY-----"
            ),
        )
    )
    tracer.flush()

    assert len(sink.traces) == 1
    assert len(sink.spans) == 2
    assert sink.flushed == 1

    # Verify required tags & USD/INR cost
    trace = sink.traces[0]
    assert trace.project_id == "proj_1"
    assert trace.task_id == "fix-url-join-008"
    assert trace.agent == "developer"
    assert trace.model == "cheap-coder"
    assert sink.spans[0].cost_usd == 0.01
    assert sink.spans[0].cost_inr == 0.85

    # Verify NO planted secret appears anywhere in serialized traces or spans
    serialized = json.dumps(
        {
            "traces": [t.model_dump() for t in sink.traces],
            "spans": [s.model_dump() for s in sink.spans],
        }
    )
    for secret in planted_secrets:
        assert secret not in serialized
    assert REDACTED in serialized


def test_tracer_sampling_drops_unsampled_runs() -> None:
    sink = InMemoryTraceSink()
    tracer = LangfuseTracer(TracingConfig(sample_rate=0.0), sink=sink)

    assert tracer.start_run(
        run_id="run_drop",
        project_id="proj_1",
        task_id="t1",
        agent="developer",
        model="cheap-coder",
    ) is False
    tracer.record_event(_ev("run_drop", 1, EventKind.MODEL_CALL, cost_usd=0.05))
    assert sink.traces == []
    assert sink.spans == []
