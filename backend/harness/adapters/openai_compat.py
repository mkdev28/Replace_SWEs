import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from backend.schemas.model import ModelReply, ToolCall, Usage

# (url, headers, payload, timeout_s) -> (status_code, response_body_text)
Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]


class AdapterError(RuntimeError):
    """Raised when a model call fails after retries or repair attempts."""


class MalformedToolCallError(AdapterError):
    """Raised when a model returns unparseable tool call arguments."""


def _default_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body


def _compute_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    prices: dict[str, tuple[float, float]] | None,
) -> float:
    if not prices or model not in prices:
        return 0.0
    in_per_1m, out_per_1m = prices[model]
    return (input_tokens * in_per_1m + output_tokens * out_per_1m) / 1_000_000.0


def _parse_reply(
    raw_body: str,
    *,
    model: str,
    prices: dict[str, tuple[float, float]] | None,
) -> ModelReply:
    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise AdapterError(f"Invalid JSON from model API: {exc}") from exc

    choices = data.get("choices") or []
    if not choices:
        raise AdapterError("Model API response contained no choices")

    choice = choices[0]
    message = choice.get("message") or {}
    text = message.get("content")
    stop_reason = str(choice.get("finish_reason") or "")

    tool_calls: list[ToolCall] = []
    for raw_tc in message.get("tool_calls") or []:
        tc_id = str(raw_tc.get("id") or "")
        fn = raw_tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                parsed = json.loads(raw_args or "{}")
            except json.JSONDecodeError as exc:
                raise MalformedToolCallError(
                    f"Malformed JSON arguments for tool '{name}': {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise MalformedToolCallError(
                    f"Tool '{name}' arguments must be a JSON object"
                )
            args = parsed
        tool_calls.append(ToolCall(id=tc_id, name=name, args=args))

    raw_usage = data.get("usage") or {}
    input_tokens = int(raw_usage.get("prompt_tokens", 0))
    output_tokens = int(raw_usage.get("completion_tokens", 0))
    cost_usd = _compute_cost_usd(model, input_tokens, output_tokens, prices)

    return ModelReply(
        text=text,
        tool_calls=tool_calls,
        usage=Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        ),
        stop_reason=stop_reason,
    )


class OpenAICompatibleAdapter:
    """ModelAdapter for OpenAI-compatible chat completion APIs (e.g. Groq)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        prices: dict[str, tuple[float, float]] | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        base_delay_s: float = 1.0,
        transport: Transport | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._prices = prices
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._transport = transport or _default_transport
        self._sleep = sleep or time.sleep

    def _send_with_retries(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> ModelReply:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        for attempt in range(self._max_retries + 1):
            try:
                status, body = self._transport(
                    self._url, headers, payload, self._timeout_s
                )
            except TimeoutError as exc:
                raise AdapterError(f"Model API call timed out: {exc}") from exc

            if status == 429 or 500 <= status < 600:
                if attempt < self._max_retries:
                    self._sleep(self._base_delay_s * (2**attempt))
                    continue
                raise AdapterError(
                    f"Model API failed after {self._max_retries} retries (HTTP {status})"
                )

            if status >= 400:
                raise AdapterError(f"Model API error HTTP {status}: {body[:600]}")

            return _parse_reply(body, model=model, prices=self._prices)

        raise AdapterError("Model API retry loop exited unexpectedly")

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        try:
            return self._send_with_retries(
                messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except MalformedToolCallError as exc:
            repair_messages = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        f"Your previous tool call was malformed ({exc}). "
                        "Retry with valid JSON object arguments."
                    ),
                },
            ]
            return self._send_with_retries(
                repair_messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
