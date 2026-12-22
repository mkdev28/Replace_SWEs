import json
from typing import Any

from backend.harness.adapters.openai_compat import OpenAICompatibleAdapter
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
    assert reply.text == "fixed it"
    assert reply.usage.input_tokens == 1_000_000
    assert reply.usage.output_tokens == 500_000
    assert reply.usage.cost_usd == 1.0


def test_openai_compat_parses_tool_calls() -> None:
    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, str]:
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
    assert reply.tool_calls[0].id == "call_1"
    assert reply.tool_calls[0].name == "read"
    assert reply.tool_calls[0].args == {"path": "app.py"}
    assert reply.stop_reason == "tool_calls"
