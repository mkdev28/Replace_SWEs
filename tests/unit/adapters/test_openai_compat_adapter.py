import json
from typing import Any

import pytest

from backend.harness.adapters.openai_compat import (
    AdapterError,
    MalformedToolCallError,
    OpenAICompatibleAdapter,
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
