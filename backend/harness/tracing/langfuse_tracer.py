from __future__ import annotations

import hashlib
import os
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from backend.harness.policy.scrub import REDACTED, scrub_secrets
from backend.schemas.events import Event, EventKind

_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "auth_token",
        "bearer",
        "password",
        "passwd",
        "private_key",
        "secret",
        "secret_key",
        "token",
    }
)


def _is_sensitive_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    if norm in _SENSITIVE_KEYS:
        return True
    return norm.endswith(("_api_key", "_secret", "_token", "_password", "_private_key"))


def scrub_payload(value: Any) -> Any:
    """Recursively scrub secrets from strings, mappings, and sequences."""
    if isinstance(value, str):
        return scrub_secrets(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_sensitive_key(key_str) and v not in (None, ""):
                cleaned[key_str] = REDACTED
            else:
                cleaned[key_str] = scrub_payload(v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [scrub_payload(item) for item in value]
    return value


class TracingConfig(BaseModel):
    """Configuration for Langfuse tracing (H5.9)."""

    enabled: bool = True
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    usd_to_inr: float = Field(default=85.0, gt=0.0)
    host: str = Field(default="https://cloud.langfuse.com")
    public_key: str | None = None
    secret_key: str | None = None


class TraceRecord(BaseModel):
    """Sanitized trace payload emitted once per sampled run."""

    trace_id: str
    project_id: str
    task_id: str
    agent: str
    model: str
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SpanRecord(BaseModel):
    """Sanitized span payload emitted for model calls, tool calls, and run outcomes."""

    trace_id: str
    span_id: str
    name: str
    kind: str
    step: int = 0
    input: Any = None
    output: Any = None
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class TraceSink(Protocol):
    """Transport interface for trace and span delivery."""

    def send_trace(self, trace: TraceRecord) -> None: ...

    def send_span(self, span: SpanRecord) -> None: ...

    def flush(self) -> None: ...


class InMemoryTraceSink:
    """Offline sink for tests and local verification."""

    def __init__(self) -> None:
        self.traces: list[TraceRecord] = []
        self.spans: list[SpanRecord] = []
        self.flushed: int = 0

    def send_trace(self, trace: TraceRecord) -> None:
        self.traces.append(trace)

    def send_span(self, span: SpanRecord) -> None:
        self.spans.append(span)

    def flush(self) -> None:
        self.flushed += 1


class JsonlTraceSink:
    """File-backed JSONL sink writing scrubbed TraceRecord and SpanRecord lines."""

    def __init__(self, path: str | Any, *, secondary: TraceSink | None = None) -> None:
        from pathlib import Path

        self.path = Path(path)
        self._secondary = secondary

    def _append(self, record_type: str, payload: dict[str, Any]) -> None:
        import json

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"record_type": record_type, **payload}, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def send_trace(self, trace: TraceRecord) -> None:
        self._append("trace", trace.model_dump(mode="json"))
        if self._secondary is not None:
            self._secondary.send_trace(trace)

    def send_span(self, span: SpanRecord) -> None:
        self._append("span", span.model_dump(mode="json"))
        if self._secondary is not None:
            self._secondary.send_span(span)

    def flush(self) -> None:
        if self._secondary is not None:
            self._secondary.flush()


class NoopTraceSink:
    """No-op sink used when Langfuse credentials are not configured."""

    def send_trace(self, trace: TraceRecord) -> None:
        pass

    def send_span(self, span: SpanRecord) -> None:
        pass

    def flush(self) -> None:
        pass


class LangfuseSdkSink:
    """Optional Langfuse SDK sink; falls back to NoopTraceSink if SDK/keys absent."""

    def __init__(self, config: TracingConfig) -> None:
        pub = config.public_key or os.environ.get("LANGFUSE_PUBLIC_KEY")
        sec = config.secret_key or os.environ.get("LANGFUSE_SECRET_KEY")
        self._client: Any = None
        if pub and sec:
            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]

                self._client = Langfuse(public_key=pub, secret_key=sec, host=config.host)
            except ImportError:
                self._client = None

    def send_trace(self, trace: TraceRecord) -> None:
        if self._client is None:
            return
        self._client.trace(
            id=trace.trace_id,
            name=f"{trace.agent}:{trace.task_id}",
            tags=trace.tags,
            metadata=trace.metadata,
        )

    def send_span(self, span: SpanRecord) -> None:
        if self._client is None:
            return
        if span.kind == "model_call":
            self._client.generation(
                trace_id=span.trace_id,
                id=span.span_id,
                name=span.name,
                input=span.input,
                output=span.output,
                metadata=span.metadata,
            )
        else:
            self._client.span(
                trace_id=span.trace_id,
                id=span.span_id,
                name=span.name,
                input=span.input,
                output=span.output,
                metadata=span.metadata,
            )

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()


def _should_sample(run_id: str, sample_rate: float) -> bool:
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    digest = hashlib.sha256(run_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return bucket <= sample_rate


class LangfuseTracer:
    """Emits scrubbed, sampled traces and spans for harness runs (H5.9)."""

    def __init__(
        self,
        config: TracingConfig | None = None,
        *,
        sink: TraceSink | None = None,
    ) -> None:
        self._config = config or TracingConfig()
        self._sink: TraceSink = sink or LangfuseSdkSink(self._config)
        self._sampled_runs: dict[str, bool] = {}
        self._span_seq = 0

    def is_sampled(self, run_id: str) -> bool:
        if not self._config.enabled:
            return False
        if run_id not in self._sampled_runs:
            self._sampled_runs[run_id] = _should_sample(run_id, self._config.sample_rate)
        return self._sampled_runs[run_id]

    def start_run(
        self,
        *,
        run_id: str,
        project_id: str,
        task_id: str,
        agent: str,
        model: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Start a trace for `run_id` if sampled; returns True if sampled."""
        if not self.is_sampled(run_id):
            return False

        tags = [
            f"project:{project_id}",
            f"task:{task_id}",
            f"agent:{agent}",
            f"model:{model}",
        ]
        trace = TraceRecord(
            trace_id=run_id,
            project_id=project_id,
            task_id=task_id,
            agent=agent,
            model=model,
            tags=tags,
            metadata=scrub_payload(metadata or {}),
        )
        self._sink.send_trace(trace)
        return True

    def record_event(self, event: Event) -> None:
        """Emit a scrubbed span for an `Event` belonging to a sampled run."""
        if not self.is_sampled(event.run_id):
            return

        self._span_seq += 1
        span_id = f"{event.run_id}:sp_{self._span_seq}"
        cost_usd = float(event.data.get("cost_usd", 0.0) or 0.0)
        cost_inr = round(cost_usd * self._config.usd_to_inr, 6)

        if event.kind == EventKind.MODEL_CALL:
            name = f"model_call:{event.data.get('model', 'unknown')}"
            inp = scrub_payload({"step": event.step, "model": event.data.get("model")})
            out = scrub_payload(
                {
                    "text": event.data.get("text"),
                    "tool_calls": event.data.get("tool_calls"),
                    "reply": event.data.get("reply"),
                    "input_tokens": event.data.get("input_tokens", 0),
                    "output_tokens": event.data.get("output_tokens", 0),
                }
            )
        elif event.kind in {EventKind.TOOL_CALL, EventKind.TOOL_RESULT}:
            tool_name = event.data.get("name") or event.data.get("call") or "tool"
            name = f"{event.kind.value}:{tool_name}"
            inp = scrub_payload(event.data.get("args"))
            out = scrub_payload(event.data.get("output"))
        else:
            name = event.kind.value
            inp = None
            out = scrub_payload(event.data)

        span = SpanRecord(
            trace_id=event.run_id,
            span_id=span_id,
            name=name,
            kind=event.kind.value,
            step=event.step,
            input=inp,
            output=out,
            cost_usd=cost_usd,
            cost_inr=cost_inr,
            metadata=scrub_payload(
                {
                    "project_id": event.project_id,
                    "ts": event.ts,
                    "ok": event.data.get("ok"),
                }
            ),
        )
        self._sink.send_span(span)

    def flush(self) -> None:
        self._sink.flush()


class TracedEventLogger:
    """Wraps JsonlEventLogger to forward every emitted Event to a LangfuseTracer."""

    def __init__(self, inner: Any, tracer: LangfuseTracer) -> None:
        self._inner = inner
        self._tracer = tracer

    @property
    def position(self) -> int:
        return int(getattr(self._inner, "position", 0))

    def emit(
        self,
        kind: EventKind | str,
        data: dict[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> Event:
        event = self._inner.emit(kind, data, step=step)
        self._tracer.record_event(event)
        return event
