import io
import json
from pathlib import Path

import pytest

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.config import ModelSpec, load_models
from backend.harness.context.trim import estimate_tokens, trim_tool_history
from backend.harness.events.jsonl import read_events
from backend.harness.loop.first_runs import (
    _PacedTrimmingAdapter,
    make_rate_limit_transport,
    run_eval_task,
    run_first_three,
)
from backend.harness.loop.pacing import ModelPacer, OversizedCallError
from backend.harness.loop.runner import run_agent
from backend.schemas.config import Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext
from tests.unit.loop.fakes import FakePolicy, FakeTool, TaskInput, make_config


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_models_yaml_loads_optional_pacing_and_trim_fields() -> None:
    cfg = load_models(Path("configs/models.yaml"))
    assert cfg.models["cheap-coder"].tokens_per_minute == 8000
    assert cfg.models["cheap-coder"].input_tokens_per_minute is None
    assert cfg.models["strong-planner"].tokens_per_minute == 8000
    assert cfg.models["qwen-test"].tokens_per_minute == 8000
    assert cfg.models["qwen-test"].input_tokens_per_minute == 7000
    for alias, spec in cfg.models.items():
        assert spec.output_reserve_tokens == 256
        if alias == "cheap-coder":
            assert spec.trim_threshold_tokens == 5000
            assert spec.keep_recent_tool_calls == 6
        else:
            assert spec.trim_threshold_tokens == 3000
            assert spec.keep_recent_tool_calls == 3


def test_pacer_rolling_window_replaces_estimate_and_carries_over_calls() -> None:
    clock = _FakeClock(start=100.0)
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)

    # First call: 4000 est in + 500 est out = 4500 <= 8000 -> no wait
    t1 = pacer.acquire(
        "m",
        estimated_input_tokens=4000,
        estimated_output_tokens=500,
        tokens_per_minute=8000,
    )
    assert t1.waited_s == 0.0
    # Replace estimate with real usage: 6000 in + 500 out = 6500
    pacer.release(t1, actual_input_tokens=6000, actual_output_tokens=500)

    # Second call at t=110 needs 3000 total -> 6500 + 3000 = 9500 > 8000 -> wait until t=160 (50s)
    clock.now = 110.0
    t2 = pacer.acquire(
        "m",
        estimated_input_tokens=2500,
        estimated_output_tokens=500,
        tokens_per_minute=8000,
    )
    assert t2.waited_s == pytest.approx(50.0)
    assert clock.now == pytest.approx(160.0)
    pacer.release(t2, actual_input_tokens=2500, actual_output_tokens=400)


def test_pacer_input_limit_and_output_guess_rule() -> None:
    clock = _FakeClock(start=0.0)
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)

    # Initial output guess uses output_reserve_tokens
    assert pacer.estimate_output_tokens("q", output_reserve_tokens=256, max_tokens=2048) == 256

    t1 = pacer.acquire(
        "q",
        estimated_input_tokens=5000,
        estimated_output_tokens=256,
        tokens_per_minute=8000,
        input_tokens_per_minute=7000,
    )
    pacer.release(t1, actual_input_tokens=5000, actual_output_tokens=600)

    # Output guess grows to last real output (600), capped at max_tokens
    assert pacer.estimate_output_tokens("q", output_reserve_tokens=256, max_tokens=2048) == 600
    assert pacer.estimate_output_tokens("q", output_reserve_tokens=256, max_tokens=400) == 400

    # Input limit (7000) triggers even though total 5000+600+2500=8100: wait 60s
    t2 = pacer.acquire(
        "q",
        estimated_input_tokens=2500,
        estimated_output_tokens=200,
        tokens_per_minute=10000,
        input_tokens_per_minute=7000,
    )
    assert t2.waited_s == pytest.approx(60.0)


def test_step_delay_uses_max_of_pacing_and_step_delay_not_sum() -> None:
    clock = _FakeClock(start=0.0)
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)

    t1 = pacer.acquire("m", estimated_input_tokens=1000, estimated_output_tokens=200, tokens_per_minute=8000)
    pacer.release(t1, actual_input_tokens=7000, actual_output_tokens=200)

    # Advance 5s: step_delay=12s -> step_wait=7s; pacing_wait=55s -> max(55, 7) = 55s (not 62s)
    clock.now = 5.0
    t2 = pacer.acquire(
        "m",
        estimated_input_tokens=1500,
        estimated_output_tokens=200,
        tokens_per_minute=8000,
        step_delay_s=12.0,
    )
    assert t2.waited_s == pytest.approx(55.0)
    pacer.release(t2, actual_input_tokens=100, actual_output_tokens=100)

    # Next call right away: pacing_wait=0s, step_delay=12s -> wait exactly 12s
    t3 = pacer.acquire(
        "m",
        estimated_input_tokens=100,
        estimated_output_tokens=100,
        tokens_per_minute=8000,
        step_delay_s=12.0,
    )
    assert t3.waited_s == pytest.approx(12.0)


def test_oversized_single_call_trims_first_then_raises_clear_error() -> None:
    clock = _FakeClock(start=0.0)
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)
    spec = ModelSpec(
        provider="groq",
        model_id="tiny",
        max_tokens=256,
        tokens_per_minute=500,
        output_reserve_tokens=100,
        trim_threshold_tokens=100,
        keep_recent_tool_calls=0,
    )
    adapter = _PacedTrimmingAdapter(
        FakeModelAdapter([ModelReply(text="ok", usage=Usage(input_tokens=10, output_tokens=5))]),
        spec=spec,
        pacer=pacer,
    )
    huge_messages = [
        {"role": "system", "content": "x" * 200},
        {"role": "user", "content": "task " + "y" * 2200},
    ]
    with pytest.raises(OversizedCallError, match="even after trimming"):
        adapter.call(huge_messages, [], model="tiny", max_tokens=256)
    assert clock.sleeps == []


def test_pacing_and_step_delay_wait_do_not_count_against_wall_seconds() -> None:
    clock = _FakeClock(start=0.0)
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)
    spec = ModelSpec(
        provider="groq",
        model_id="m",
        max_tokens=256,
        tokens_per_minute=8000,
        output_reserve_tokens=100,
    )
    inner = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read", args={"value": "a"})],
                usage=Usage(input_tokens=500, output_tokens=50),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=500, output_tokens=50),
                stop_reason="tool_calls",
            ),
        ]
    )
    paced = _PacedTrimmingAdapter(inner, spec=spec, pacer=pacer, step_delay_s=30.0)
    ctx = RunContext(
        model=paced,
        tools={"read": FakeTool("read"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    # Wall limit is only 5s, while step delay pauses 30s between calls -> must still finish done
    res = run_agent(
        make_config(tools=["read", "finish"], limits=Limits(wall_seconds=5)),
        TaskInput(),
        ctx,
        clock=clock,
    )
    assert res.status == "done"
    assert clock.now == pytest.approx(30.0)


def test_trim_tool_history_preserves_system_task_pairs_and_recent_results() -> None:
    messages: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug in repo"},
    ]
    for i in range(5):
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps({"path": f"src/file_{i}.py"}),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "name": "read",
                "content": f"CONTENT_{i}_" + ("a" * 3000),
            }
        )

    assert estimate_tokens(messages) > 3000
    trimmed, count = trim_tool_history(
        messages,
        [],
        threshold_tokens=3000,
        keep_recent_tool_calls=3,
    )
    assert count == 2
    assert len(trimmed) == len(messages)
    assert trimmed[0] == messages[0]
    assert trimmed[1] == messages[1]

    # Old tool results shortened with tool name, file, and note
    assert trimmed[3]["content"] == "[trimmed read result for src/file_0.py; read it again if needed]"
    assert trimmed[5]["content"] == "[trimmed read result for src/file_1.py; read it again if needed]"
    # Last 3 tool results kept in full
    assert trimmed[7]["content"] == messages[7]["content"]
    assert trimmed[9]["content"] == messages[9]["content"]
    assert trimmed[11]["content"] == messages[11]["content"]
    # Original list untouched (full logs preserved)
    assert messages[3]["content"].startswith("CONTENT_0_")


def test_changing_only_models_yaml_changes_pacing_and_trim_behaviour(tmp_path: Path) -> None:
    def _write_models(path: Path, *, tpm: int | None, trim_threshold: int | None) -> None:
        entry: dict = {
            "provider": "groq",
            "model_id": "openai/gpt-oss-20b",
            "max_tokens": 512,
        }
        if tpm is not None:
            entry["tokens_per_minute"] = tpm
        if trim_threshold is not None:
            entry["trim_threshold_tokens"] = trim_threshold
            entry["keep_recent_tool_calls"] = 0
        path.write_text(
            json.dumps(
                {
                    "models": {
                        "cheap-coder": entry,
                        "strong-planner": {
                            "provider": "groq",
                            "model_id": "openai/gpt-oss-120b",
                            "max_tokens": 512,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

    def _make_adapter():
        return FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="read", args={"path": "src/pagination.py"})],
                    usage=Usage(input_tokens=1800, output_tokens=100),
                    stop_reason="tool_calls",
                ),
                ModelReply(
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="edit",
                            args={
                                "path": "src/pagination.py",
                                "old_text": "start + page_size - 1",
                                "new_text": "start + page_size",
                            },
                        )
                    ],
                    usage=Usage(input_tokens=1800, output_tokens=100),
                    stop_reason="tool_calls",
                ),
                ModelReply(
                    tool_calls=[ToolCall(id="c3", name="finish", args={"summary": "fixed"})],
                    usage=Usage(input_tokens=1800, output_tokens=100),
                    stop_reason="tool_calls",
                ),
            ]
        )

    # Config A: no pacing, no trimming
    cfg_a = tmp_path / "models_a.yaml"
    _write_models(cfg_a, tpm=None, trim_threshold=None)
    clock_a = _FakeClock()
    out_a = io.StringIO()
    res_a = run_eval_task(
        "fix-pagination-001",
        adapter=_make_adapter(),
        models_path=cfg_a,
        log_dir=tmp_path / "logs_a",
        clock=clock_a,
        sleep_fn=clock_a.sleep,
        call_report_out=out_a,
    )
    assert res_a.run_status == "done"
    assert clock_a.sleeps == []
    assert "call step=1 in=1800 out=100" in out_a.getvalue()
    assert all("trimmed=0" in ln for ln in out_a.getvalue().splitlines() if ln.startswith("call "))

    # Config B: same adapter & code, only models.yaml changed -> tight TPM + low trim threshold
    cfg_b = tmp_path / "models_b.yaml"
    _write_models(cfg_b, tpm=3000, trim_threshold=100)
    clock_b = _FakeClock()
    out_b = io.StringIO()
    res_b = run_eval_task(
        "fix-pagination-001",
        adapter=_make_adapter(),
        models_path=cfg_b,
        log_dir=tmp_path / "logs_b",
        clock=clock_b,
        sleep_fn=clock_b.sleep,
        call_report_out=out_b,
    )
    assert res_b.run_status == "done"
    assert len(clock_b.sleeps) >= 1
    assert any("trimmed=0" not in ln for ln in out_b.getvalue().splitlines() if ln.startswith("call "))

    # Full tool results still preserved in JSONL run log
    events = read_events(res_b.log_path)
    tool_events = [e for e in events if e.kind == EventKind.TOOL_RESULT]
    assert tool_events
    assert not any("[trimmed " in str(e.data.get("output", "")) for e in tool_events)


def test_pacer_carries_over_across_tasks_in_batch(tmp_path: Path) -> None:
    models_cfg = tmp_path / "models.yaml"
    models_cfg.write_text(
        json.dumps(
            {
                "models": {
                    "cheap-coder": {
                        "provider": "groq",
                        "model_id": "fake/shared-window",
                        "max_tokens": 512,
                        "tokens_per_minute": 2500,
                        "output_reserve_tokens": 100,
                    },
                    "strong-planner": {
                        "provider": "groq",
                        "model_id": "fake/planner",
                        "max_tokens": 512,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    clock = _FakeClock()
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)
    out = io.StringIO()

    def _adapter_factory(_tid: str):
        return FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="finish",
                            args={"summary": "ok"},
                        )
                    ],
                    usage=Usage(input_tokens=1600, output_tokens=200),
                    stop_reason="tool_calls",
                )
            ]
        )

    run_first_three(
        task_ids=("fix-pagination-001", "fix-discount-002"),
        adapter_factory=_adapter_factory,
        models_path=models_cfg,
        log_dir=tmp_path / "logs",
        clock=clock,
        sleep_fn=clock.sleep,
        pacer=pacer,
        call_report_out=out,
    )
    # Second task must wait for first task's 1800 tokens to leave the 60s rolling window
    assert any(s >= 59.0 for s in clock.sleeps)


def test_rate_limit_429_adds_two_second_buffer() -> None:
    sleeps: list[float] = []
    calls = 0

    def _raw_http(*_args):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 429, {"Retry-After": "3"}, '{"error": {"message": "TPM"}}'
        return 200, {}, '{"choices": []}'

    transport = make_rate_limit_transport(
        max_429_retries=1,
        sleep_fn=sleeps.append,
        raw_http=_raw_http,
    )
    status, _body = transport("https://example.com", {}, {}, 10.0)
    assert status == 200
    assert sleeps == [5.0]


def test_trim_tool_history_preserves_gemini_thought_signature() -> None:
    sig = "gem-sig-keep-me"
    messages: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c0",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "src/a.py"}'},
                    "extra_content": {"google": {"thought_signature": sig}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c0",
            "name": "read",
            "content": "A" * 4000,
        },
    ]
    trimmed, count = trim_tool_history(
        messages,
        [],
        threshold_tokens=100,
        keep_recent_tool_calls=0,
    )
    assert count == 1
    assert trimmed[2]["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": sig}}
    assert "[trimmed read result for src/a.py" in trimmed[3]["content"]


def test_forced_trim_progressively_reduces_to_zero_and_clamps_provider_max_tokens() -> None:
    clock = _FakeClock(start=0.0)
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)
    spec = ModelSpec(
        provider="groq",
        model_id="m",
        max_tokens=8192,
        tokens_per_minute=8000,
        output_reserve_tokens=256,
        trim_threshold_tokens=5000,
        keep_recent_tool_calls=6,
    )
    # Build 6 recent tool calls (~2000 chars each = ~500 tokens each -> ~3000+ tool tokens)
    # so keep=6 alone would exceed 8000 when combined with a large previous output (6000).
    inner = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id=f"c{i}", name="read", args={"path": f"f{i}.py"})],
                usage=Usage(input_tokens=600, output_tokens=50 if i < 5 else 6000),
                stop_reason="tool_calls",
            )
            for i in range(6)
        ]
        + [
            ModelReply(
                tool_calls=[ToolCall(id="fin", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=500, output_tokens=50),
                stop_reason="tool_calls",
            )
        ]
    )
    read_tool = FakeTool("read", ok=True, output="X" * 2000)
    paced = _PacedTrimmingAdapter(inner, spec=spec, pacer=pacer)
    ctx = RunContext(
        model=paced,
        tools={"read": read_tool, "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    res = run_agent(
        make_config(tools=["read", "finish"], limits=Limits(max_steps=10)),
        TaskInput(),
        ctx,
        clock=clock,
        max_tokens=8192,
    )
    assert res.status == "done"
    # On step 7 (after 6000-token output), forced trim dropped kept tool calls and clamped max_tokens <= 8000 - est_in
    last_call = inner.calls[-1]
    assert last_call.max_tokens < 8192
    assert any("[trimmed read result" in str(m.get("content", "")) for m in last_call.messages)
    assert estimate_tokens(last_call.messages, last_call.tools) + last_call.max_tokens <= 8000


def test_true_oversized_call_suspends_as_blocked_without_crashing() -> None:
    clock = _FakeClock(start=0.0)
    pacer = ModelPacer(clock=clock, sleep=clock.sleep)
    spec = ModelSpec(
        provider="groq",
        model_id="m",
        max_tokens=8192,
        tokens_per_minute=500,
        output_reserve_tokens=256,
        trim_threshold_tokens=300,
        keep_recent_tool_calls=6,
    )
    inner = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="finish", args={"value": "done"})],
                usage=Usage(input_tokens=400, output_tokens=50),
                stop_reason="tool_calls",
            )
        ]
    )
    paced = _PacedTrimmingAdapter(inner, spec=spec, pacer=pacer)
    ctx = RunContext(
        model=paced,
        tools={"finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    res = run_agent(
        make_config(tools=["finish"]),
        TaskInput(),
        ctx,
        clock=clock,
        max_tokens=8192,
    )
    assert res.status == "blocked"
    assert "per-minute limit" in res.reason

