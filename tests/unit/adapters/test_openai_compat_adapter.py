import json
from typing import Any

import pytest

from backend.harness.adapters.openai_compat import (
    AdapterError,
    DailyQuotaExceededError,
    MalformedToolCallError,
    OpenAICompatibleAdapter,
    RateLimitError,
    is_daily_quota_error,
    parse_retry_after,
)
from backend.schemas.model import ModelAdapter


def _ok_response(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 25,
    finish_reason: str = "stop",
) -> tuple[int, str]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    body = {
        "choices": [{"message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }
    return 200, json.dumps(body)


def test_openai_compat_satisfies_protocol() -> None:
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        transport=lambda u, h, p, t: _ok_response(content="hi"),
    )
    assert isinstance(adapter, ModelAdapter)


def test_openai_compat_parses_text_and_calculates_cost() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        captured.append((url, payload))
        return _ok_response(
            content="fixed it",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
        )

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1/",
        api_key="test-key",
        prices={"test-model": (0.50, 1.00)},
        transport=transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "hello"}],
        [],
        model="test-model",
        max_tokens=256,
    )

    assert captured[0][0] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured[0][1]["temperature"] == 0.0
    assert "tools" not in captured[0][1]
    assert "tool_choice" not in captured[0][1]
    assert reply.text == "fixed it"
    assert reply.usage.input_tokens == 1_000_000
    assert reply.usage.output_tokens == 500_000
    assert reply.usage.cost_usd == 1.0


def test_openai_compat_parses_tool_calls() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        captured_payloads.append(payload)
        return _ok_response(
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": json.dumps({"path": "app.py"}),
                    },
                }
            ],
            finish_reason="tool_calls",
        )

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        transport=transport,
    )
    tools = [{"type": "function", "function": {"name": "read"}}]
    reply = adapter.call(
        [{"role": "user", "content": "read app.py"}],
        tools,
        model="test-model",
        max_tokens=256,
    )

    assert len(reply.tool_calls) == 1
    assert captured_payloads[0]["tool_choice"] == "auto"
    assert reply.tool_calls[0].id == "call_1"
    assert reply.tool_calls[0].name == "read"
    assert reply.tool_calls[0].args == {"path": "app.py"}
    assert reply.stop_reason == "tool_calls"


def test_openai_compat_retries_on_429_and_5xx_with_backoff() -> None:
    responses = [
        (429, "rate limited"),
        (503, "server error"),
        _ok_response(content="recovered"),
    ]
    sleeps: list[float] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        return responses.pop(0)

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        max_retries=3,
        base_delay_s=0.5,
        transport=transport,
        sleep=sleeps.append,
    )
    reply = adapter.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=16)
    assert reply.text == "recovered"
    assert sleeps == [0.5, 1.0]


def test_openai_compat_raises_after_max_retries() -> None:
    sleeps: list[float] = []
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        max_retries=2,
        base_delay_s=0.25,
        transport=lambda u, h, p, t: (429, "still limited"),
        sleep=sleeps.append,
    )
    with pytest.raises(AdapterError, match="after 2 retries"):
        adapter.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=16)
    assert sleeps == [0.25, 0.5]


def test_openai_compat_timeout_raises_adapter_error() -> None:
    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        raise TimeoutError("read timed out")

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        transport=transport,
    )
    with pytest.raises(AdapterError, match="timed out"):
        adapter.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=16)


def test_openai_compat_repairs_malformed_tool_call_once() -> None:
    seen_messages: list[list[dict[str, Any]]] = []
    responses = [
        _ok_response(
            tool_calls=[
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{bad json"},
                }
            ],
            finish_reason="tool_calls",
        ),
        _ok_response(
            tool_calls=[
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "ok.py"}'},
                }
            ],
            finish_reason="tool_calls",
        ),
    ]

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        seen_messages.append(payload["messages"])
        return responses.pop(0)

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        transport=transport,
    )
    reply = adapter.call([{"role": "user", "content": "read ok.py"}], [], model="m", max_tokens=32)
    assert len(seen_messages) == 2
    assert "malformed" in seen_messages[1][-1]["content"].lower()
    assert reply.tool_calls[0].args == {"path": "ok.py"}


def test_openai_compat_raises_when_repair_also_malformed() -> None:
    bad = _ok_response(
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "read", "arguments": "{still bad"},
            }
        ],
        finish_reason="tool_calls",
    )
    calls = 0

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        return bad

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        transport=transport,
    )
    with pytest.raises(MalformedToolCallError):
        adapter.call([{"role": "user", "content": "read"}], [], model="m", max_tokens=32)
    assert calls == 2


def _groq_json_tool_use_failed() -> tuple[int, str]:
    body = {
        "error": {
            "message": (
                "Tool call validation failed: tool call validation failed: "
                "attempted to call tool 'json' which was not in request.tools"
            ),
            "type": "invalid_request_error",
            "code": "tool_use_failed",
            "failed_generation": (
                '{"name": "json", "arguments": {\n'
                '  "summary": "Fixed apply_discount."\n'
                "}}"
            ),
        }
    }
    return 400, json.dumps(body)


def test_openai_compat_retries_groq_tool_use_failed_for_json_once() -> None:
    seen_messages: list[list[dict[str, Any]]] = []
    responses = [
        _groq_json_tool_use_failed(),
        _ok_response(
            tool_calls=[
                {
                    "id": "call_finish",
                    "type": "function",
                    "function": {
                        "name": "finish",
                        "arguments": json.dumps({"summary": "Fixed apply_discount."}),
                    },
                }
            ],
            finish_reason="tool_calls",
        ),
    ]

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        seen_messages.append(payload["messages"])
        return responses.pop(0)

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "fix discount"}],
        [{"type": "function", "function": {"name": "finish"}}],
        model="openai/gpt-oss-120b",
        max_tokens=256,
    )

    assert len(seen_messages) == 2
    assert seen_messages[1][-1] == {
        "role": "user",
        "content": "There is no tool named json. Call finish.",
    }
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].name == "finish"
    assert reply.tool_calls[0].args == {"summary": "Fixed apply_discount."}


def test_openai_compat_returns_no_tool_calls_when_groq_tool_use_failed_repeats() -> None:
    seen_messages: list[list[dict[str, Any]]] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        seen_messages.append(payload["messages"])
        return _groq_json_tool_use_failed()

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "fix discount"}],
        [{"type": "function", "function": {"name": "finish"}}],
        model="openai/gpt-oss-120b",
        max_tokens=256,
    )

    assert len(seen_messages) == 2
    assert seen_messages[1][-1] == {
        "role": "user",
        "content": "There is no tool named json. Call finish.",
    }
    assert reply.tool_calls == []
    assert "[rejected:tool_use_failed]" in (reply.text or "")
    assert "failed_generation=" in (reply.text or "")
    assert reply.stop_reason == "tool_use_failed"


def test_openai_compat_does_not_rewrite_json_tool_call_to_finish() -> None:
    responses = [
        _ok_response(
            tool_calls=[
                {
                    "id": "c_json",
                    "type": "function",
                    "function": {"name": "json", "arguments": '{"summary": "done"}'},
                }
            ],
            finish_reason="tool_calls",
        )
    ]
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        transport=lambda u, h, p, t: responses.pop(0),
    )
    reply = adapter.call(
        [{"role": "user", "content": "fix discount"}],
        [{"type": "function", "function": {"name": "finish"}}],
        model="openai/gpt-oss-120b",
        max_tokens=256,
    )
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].name == "json"


def _groq_output_parse_failed() -> tuple[int, str]:
    body = {
        "error": {
            "message": (
                "Parsing failed. The model generated output that could not be parsed. "
                "Please adjust your prompt. See 'failed_generation' for more details."
            ),
            "type": "invalid_request_error",
            "code": "output_parse_failed",
            "failed_generation": "We need to finish with finish tool. Provide summary.",
        }
    }
    return 400, json.dumps(body)


def test_openai_compat_retries_groq_output_parse_failed_once() -> None:
    seen_messages: list[list[dict[str, Any]]] = []
    responses = [
        _groq_output_parse_failed(),
        _ok_response(
            tool_calls=[
                {
                    "id": "call_finish",
                    "type": "function",
                    "function": {
                        "name": "finish",
                        "arguments": json.dumps({"summary": "Fixed apply_discount."}),
                    },
                }
            ],
            finish_reason="tool_calls",
        ),
    ]

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        seen_messages.append(payload["messages"])
        return responses.pop(0)

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "fix discount"}],
        [{"type": "function", "function": {"name": "finish"}}],
        model="openai/gpt-oss-120b",
        max_tokens=256,
    )

    assert len(seen_messages) == 2
    assert "could not be parsed" in seen_messages[1][-1]["content"].lower()
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].name == "finish"


def test_openai_compat_returns_no_tool_calls_when_output_parse_failed_repeats() -> None:
    seen_messages: list[list[dict[str, Any]]] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        seen_messages.append(payload["messages"])
        return _groq_output_parse_failed()

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "fix discount"}],
        [{"type": "function", "function": {"name": "finish"}}],
        model="openai/gpt-oss-120b",
        max_tokens=256,
    )

    assert len(seen_messages) == 2
    assert reply.tool_calls == []
    assert "[rejected:output_parse_failed]" in (reply.text or "")
    assert "failed_generation=" in (reply.text or "")
    assert reply.stop_reason == "output_parse_failed"


def test_openai_compat_retries_any_400_with_failed_generation_then_returns_no_tools() -> None:
    body = json.dumps(
        {
            "error": {
                "message": "Generation failed validation.",
                "type": "invalid_request_error",
                "code": "custom_parse_error",
                "failed_generation": "oops not a tool call",
            }
        }
    )
    seen_messages: list[list[dict[str, Any]]] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        seen_messages.append(payload["messages"])
        return 400, body

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "fix discount"}],
        [{"type": "function", "function": {"name": "finish"}}],
        model="openai/gpt-oss-120b",
        max_tokens=256,
    )

    assert len(seen_messages) == 2
    repair_prompt = seen_messages[1][-1]["content"].lower()
    assert "call a tool" in repair_prompt
    assert "finish" in repair_prompt
    assert reply.tool_calls == []
    assert reply.stop_reason == "custom_parse_error"


def test_openai_compat_raises_on_other_400_errors() -> None:
    body = json.dumps(
        {
            "error": {
                "message": "Invalid model specified.",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
        }
    )
    calls = 0

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        return 400, body

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=transport,
    )
    with pytest.raises(AdapterError, match="HTTP 400"):
        adapter.call(
            [{"role": "user", "content": "fix discount"}],
            [{"type": "function", "function": {"name": "finish"}}],
            model="bad-model",
            max_tokens=256,
        )
    assert calls == 1


def test_openai_compat_logs_rejected_code_and_failed_generation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="super-secret-api-key",
        max_retries=0,
        transport=lambda u, h, p, t: _groq_json_tool_use_failed(),
    )
    with caplog.at_level("WARNING", logger="backend.harness.adapters.openai_compat"):
        reply = adapter.call(
            [{"role": "user", "content": "fix discount"}],
            [{"type": "function", "function": {"name": "finish"}}],
            model="openai/gpt-oss-120b",
            max_tokens=256,
        )

    assert reply.tool_calls == []
    assert len(caplog.records) == 2
    for record in caplog.records:
        msg = record.getMessage()
        assert "code=tool_use_failed" in msg
        assert "failed_generation=" in msg
        assert "super-secret-api-key" not in msg


def test_openai_compat_sets_tool_choice_auto_for_developer_agent() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        captured_payloads.append(payload)
        return _ok_response(
            tool_calls=[
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "finish", "arguments": '{"summary": "done"}'},
                }
            ],
            finish_reason="tool_calls",
        )

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        transport=transport,
    )
    adapter.call(
        [
            {"role": "system", "content": "# Developer Agent\n\nFollow rules."},
            {"role": "user", "content": "fix pagination"},
        ],
        [{"type": "function", "function": {"name": "finish"}}],
        model="openai/gpt-oss-120b",
        max_tokens=256,
    )
    assert captured_payloads[0]["tool_choice"] == "auto"


def test_parse_retry_after_supports_seconds_http_date_and_fallbacks() -> None:
    import email.utils
    from datetime import UTC, datetime

    now_dt = datetime(2026, 12, 24, 12, 0, 0, tzinfo=UTC)
    now_ts = now_dt.timestamp()

    # Seconds format (clamped to max_wait_s)
    assert parse_retry_after("7.5", default_s=1.0, max_wait_s=60.0, now=now_ts) == 7.5
    assert parse_retry_after("120", default_s=1.0, max_wait_s=60.0, now=now_ts) == 60.0
    assert parse_retry_after("-5", default_s=1.0, max_wait_s=60.0, now=now_ts) == 0.0

    # HTTP-date format (future, capped, and past)
    future_hdr = email.utils.format_datetime(
        datetime(2026, 12, 24, 12, 0, 12, tzinfo=UTC), usegmt=True
    )
    assert parse_retry_after(future_hdr, default_s=1.0, max_wait_s=60.0, now=now_ts) == pytest.approx(12.0)
    far_future_hdr = email.utils.format_datetime(
        datetime(2026, 12, 24, 12, 5, 0, tzinfo=UTC), usegmt=True
    )
    assert parse_retry_after(far_future_hdr, default_s=1.0, max_wait_s=30.0, now=now_ts) == 30.0
    past_hdr = email.utils.format_datetime(
        datetime(2026, 12, 24, 11, 59, 50, tzinfo=UTC), usegmt=True
    )
    assert parse_retry_after(past_hdr, default_s=1.0, max_wait_s=60.0, now=now_ts) == 0.0

    # Missing / invalid fall back to capped exponential default
    assert parse_retry_after(None, default_s=4.0, max_wait_s=60.0, now=now_ts) == 4.0
    assert parse_retry_after("", default_s=4.0, max_wait_s=60.0, now=now_ts) == 4.0
    assert parse_retry_after("not-a-date", default_s=8.0, max_wait_s=5.0, now=now_ts) == 5.0
    assert parse_retry_after("nan", default_s=2.0, max_wait_s=60.0, now=now_ts) == 2.0


def test_openai_compat_stops_immediately_on_daily_quota_exhaustion() -> None:
    daily_body = json.dumps(
        {
            "error": {
                "message": "Rate limit reached for model on tokens per day (TPD): Limit 200000.",
                "type": "tokens",
                "code": "rate_limit_exceeded",
            }
        }
    )
    assert is_daily_quota_error(daily_body) is True
    assert is_daily_quota_error('{"error": {"message": "tokens per minute (TPM)"}}') is False

    calls = 0
    sleeps: list[float] = []

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        return 429, daily_body

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=5,
        transport=transport,
        sleep=sleeps.append,
    )
    with pytest.raises(DailyQuotaExceededError, match="tokens per day"):
        adapter.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=16)
    assert calls == 1
    assert sleeps == []


def test_openai_compat_caps_exponential_backoff_and_raises_rate_limit_error() -> None:
    sleeps: list[float] = []
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=4,
        base_delay_s=2.0,
        max_wait_s=5.0,
        transport=lambda u, h, p, t: (429, '{"error": {"message": "TPM limit"}}'),
        sleep=sleeps.append,
    )
    with pytest.raises(RateLimitError, match="TPM limit") as exc_info:
        adapter.call([{"role": "user", "content": "hi"}], [], model="m", max_tokens=16)
    assert sleeps == [2.0, 4.0, 5.0, 5.0]
    assert exc_info.value.attempts == 5


def test_openai_compat_preserves_gemini_thought_signature_on_tool_calls() -> None:
    captured_payloads: list[dict[str, Any]] = []
    sig = "opaque-gemini-thought-sig-12345"

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
        captured_payloads.append(payload)
        if len(captured_payloads) == 1:
            return _ok_response(
                tool_calls=[
                    {
                        "id": "call_gem_1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path": "a.py"}'},
                        "extra_content": {"google": {"thought_signature": sig}},
                    }
                ],
                finish_reason="tool_calls",
            )
        return _ok_response(content="done", finish_reason="stop")

    adapter = OpenAICompatibleAdapter(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key="test-key",
        transport=transport,
    )
    reply1 = adapter.call(
        [{"role": "user", "content": "read a.py"}],
        [{"type": "function", "function": {"name": "read"}}],
        model="gemini-2.5-flash",
        max_tokens=128,
    )
    assert reply1.tool_calls[0].id == "call_gem_1"

    # Follow-up request carries the assistant tool_calls history without extra_content;
    # adapter must re-attach extra_content.google.thought_signature unchanged.
    history = [
        {"role": "user", "content": "read a.py"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_gem_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_gem_1",
            "name": "read",
            "content": "print(1)",
        },
    ]
    adapter.call(
        history,
        [{"type": "function", "function": {"name": "read"}}],
        model="gemini-2.5-flash",
        max_tokens=128,
    )
    assert captured_payloads[0]["tool_choice"] == "auto"
    sent_tc = captured_payloads[1]["messages"][1]["tool_calls"][0]
    assert sent_tc["extra_content"] == {"google": {"thought_signature": sig}}
    # Original caller history dict must not be mutated
    assert "extra_content" not in history[1]["tool_calls"][0]
