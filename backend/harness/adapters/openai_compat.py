import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from backend.schemas.model import ModelReply, ToolCall, Usage

logger = logging.getLogger(__name__)

# (url, headers, payload, timeout_s) -> (status_code, response_body_text)
Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]


class AdapterError(RuntimeError):
    """Raised when a model call fails after retries or repair attempts."""


class MalformedToolCallError(AdapterError):
    """Raised when a model returns unparseable tool call arguments."""


class _ToolUseFailedError(MalformedToolCallError):
    """Raised on provider HTTP 400 tool/output parse errors (e.g. Groq)."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        failed_generation: str,
        repair_message: str,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.failed_generation = failed_generation
        self.repair_message = repair_message


_UNKNOWN_TOOL_RE = re.compile(
    r"attempted to call tool ['\"]?(?P<tool>[^'\"\s]+)['\"]?",
    re.IGNORECASE,
)
_RECOVERABLE_GROQ_CODES = frozenset({"tool_use_failed", "output_parse_failed"})


def _is_developer_agent(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        if msg.get("role") == "system":
            content = str(msg.get("content") or "")
            return content.lstrip().startswith("# Developer Agent")
    return False


def _extract_tool_names(tools: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    for entry in tools or []:
        fn = entry.get("function") if isinstance(entry, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _parse_tool_use_failed(
    status: int,
    body: str,
    tools: list[dict[str, Any]] | None = None,
) -> _ToolUseFailedError | None:
    if status != 400:
        return None
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        if "failed_generation" not in body:
            return None
        return _ToolUseFailedError(
            f"Model API error HTTP {status}: {body[:600]}",
            code="failed_generation",
            failed_generation=body[:400],
            repair_message=(
                "Your previous output could not be parsed. "
                "Call a tool (call finish if the work is done) with valid JSON object arguments."
            ),
        )
    error = data.get("error") if isinstance(data, dict) else None
    error_dict = error if isinstance(error, dict) else {}
    code = str(error_dict.get("code") or "")
    has_failed_generation = (
        "failed_generation" in error_dict
        or (isinstance(data, dict) and "failed_generation" in data)
        or "failed_generation" in body
    )
    if code not in _RECOVERABLE_GROQ_CODES and not has_failed_generation:
        return None

    raw_failed_gen = error_dict.get("failed_generation")
    if raw_failed_gen is None and isinstance(data, dict):
        raw_failed_gen = data.get("failed_generation")
    failed_generation = (
        str(raw_failed_gen)[:400] if raw_failed_gen is not None else ""
    )
    err_msg = str(error_dict.get("message") or "")
    if "did not match schema" in err_msg and not has_failed_generation:
        return None
    match = _UNKNOWN_TOOL_RE.search(err_msg)
    if match:
        bad_tool = match.group("tool")
        if bad_tool == "json":
            repair_message = "There is no tool named json. Call finish."
        else:
            available = _extract_tool_names(tools)
            available_note = (
                f" Available tools: {', '.join(available)}." if available else ""
            )
            repair_message = (
                f"There is no tool named {bad_tool}.{available_note} "
                "Call a tool (call finish if the work is done)."
            )
    elif code == "output_parse_failed" or has_failed_generation:
        repair_message = (
            "Your previous output could not be parsed. "
            "Call a tool (call finish if the work is done) with valid JSON object arguments."
        )
    else:
        repair_message = (
            f"Your previous tool call was malformed ({err_msg}). "
            "Retry with valid JSON object arguments."
        )
    return _ToolUseFailedError(
        f"Model API error HTTP {status}: {body[:600]}",
        code=code or "failed_generation",
        failed_generation=failed_generation,
        repair_message=repair_message,
    )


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
            payload["tool_choice"] = (
                "required" if _is_developer_agent(messages) else "auto"
            )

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
                tool_use_failed = _parse_tool_use_failed(status, body, tools)
                if tool_use_failed is not None:
                    logger.warning(
                        "Rejected model output: code=%s failed_generation=%s",
                        tool_use_failed.code,
                        tool_use_failed.failed_generation,
                    )
                    raise tool_use_failed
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
            is_tool_use_failed = isinstance(exc, _ToolUseFailedError)
            feedback = (
                exc.repair_message
                if is_tool_use_failed
                else (
                    f"Your previous tool call was malformed ({exc}). "
                    "Retry with valid JSON object arguments."
                )
            )
            repair_messages = [
                *messages,
                {"role": "user", "content": feedback},
            ]
            try:
                return self._send_with_retries(
                    repair_messages,
                    tools,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except MalformedToolCallError as retry_exc:
                if is_tool_use_failed:
                    final_code = (
                        retry_exc.code
                        if isinstance(retry_exc, _ToolUseFailedError)
                        else exc.code
                    )
                    final_fg = (
                        retry_exc.failed_generation
                        if isinstance(retry_exc, _ToolUseFailedError)
                        else str(retry_exc)
                    )
                    return ModelReply(
                        text=f"[rejected:{final_code}] failed_generation={final_fg}",
                        tool_calls=[],
                        usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0),
                        stop_reason=final_code,
                    )
                raise
