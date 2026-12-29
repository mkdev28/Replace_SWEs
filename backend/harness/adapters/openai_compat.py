import copy
import email.utils
import json
import logging
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC
from typing import Any

from backend.schemas.model import ModelReply, ToolCall, Usage

logger = logging.getLogger(__name__)

# (url, headers, payload, timeout_s) -> (status_code, response_body_text)
Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]


class AdapterError(RuntimeError):
    """Raised when a model call fails after retries or repair attempts."""


class RateLimitError(AdapterError):
    """Raised when HTTP 429 rate-limit retries are exhausted."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int = 0,
        detail: str = "",
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.detail = detail


class DailyQuotaExceededError(RateLimitError):
    """Raised immediately when a provider reports daily quota exhaustion."""


class MalformedToolCallError(AdapterError):
    """Raised when a model returns unparseable tool call arguments."""


class ServerError(AdapterError):
    """Raised when HTTP 5xx, timeout, or network retries are exhausted."""


class ContextTooLongError(AdapterError):
    """Raised when the provider rejects a request for exceeding context length."""


_CONTEXT_TOO_LONG_RE = re.compile(
    r"(context[_ ]length[_ ]exceeded|maximum context length|prompt is too long|"
    r"too many tokens|context window|reduce the length of the messages|"
    r"input is too long|request too large)",
    re.IGNORECASE,
)


def is_context_too_long_error(status: int, body: str) -> bool:
    """Return True when HTTP 400/413 indicates prompt/context length exceeded."""
    return status in {400, 413} and bool(_CONTEXT_TOO_LONG_RE.search(body or ""))


_DAILY_QUOTA_RE = re.compile(
    r"(tokens per day|requests per day|\btpd\b|\brpd\b|"
    r"daily quota|daily limit|quota exceeded for today|insufficient_quota)",
    re.IGNORECASE,
)


def extract_provider_error_detail(body: str, max_chars: int = 300) -> str:
    """Extract a concise, safe summary string from a provider error response body."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body.strip()[:max_chars]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or "").strip()
            msg = str(err.get("message") or "").strip()
            if code and msg:
                return f"{code}: {msg}"[:max_chars]
            if msg:
                return msg[:max_chars]
            if code:
                return code[:max_chars]
        if isinstance(err, str):
            return err[:max_chars]
    return body.strip()[:max_chars]


def is_daily_quota_error(body: str) -> bool:
    """Return True when an HTTP 429 response indicates daily quota exhaustion."""
    detail = extract_provider_error_detail(body, max_chars=800)
    return bool(_DAILY_QUOTA_RE.search(detail) or _DAILY_QUOTA_RE.search(body))


def parse_retry_after(
    header_value: str | None,
    *,
    default_s: float,
    max_wait_s: float = 60.0,
    now: float | None = None,
) -> float:
    """Parse HTTP Retry-After header (seconds or HTTP-date), with capped fallback."""
    fallback = min(max(0.0, default_s), max_wait_s)
    if header_value is None:
        return fallback
    raw = header_value.strip()
    if not raw:
        return fallback
    try:
        parsed = float(raw)
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            return fallback
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        current = time.time() if now is None else now
        delta = dt.timestamp() - current
        if delta < 0:
            return 0.0
        return min(delta, max_wait_s)
    if not math.isfinite(parsed):
        return fallback
    if parsed < 0:
        return 0.0
    return min(parsed, max_wait_s)


class _ToolUseFailedError(MalformedToolCallError):
    """Raised on provider HTTP 400 tool/output parse errors (e.g. Groq)."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        failed_generation: str,
        repair_message: str,
        has_failed_generation: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.failed_generation = failed_generation
        self.repair_message = repair_message
        self.has_failed_generation = has_failed_generation


_TOOL_VALIDATION_RE = re.compile(
    r"parameters for tool (?P<tool>[\w.-]+) did not match schema:\s*"
    r"(?:errors:\s*\[(?P<errors_bracket>.+?)\]|(?P<errors_plain>[^\"{}]+))",
    re.IGNORECASE,
)
_UNKNOWN_TOOL_RE = re.compile(
    r"attempted to call tool ['\"]?(?P<tool>[^'\"\s]+)['\"]?",
    re.IGNORECASE,
)
_RECOVERABLE_GROQ_CODES = frozenset({"tool_use_failed", "output_parse_failed"})


def _extract_tool_names(tools: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    for entry in tools or []:
        fn = entry.get("function") if isinstance(entry, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _format_tool_validation_feedback(
    err_msg: str,
    tools: list[dict[str, Any]] | None = None,
    *,
    code: str = "",
    has_failed_generation: bool = False,
) -> str:
    """Build targeted repair feedback for provider-side tool validation errors."""
    unknown_match = _UNKNOWN_TOOL_RE.search(err_msg)
    if unknown_match:
        bad_tool = unknown_match.group("tool")
        if bad_tool == "json":
            return "There is no tool named json. Call finish."
        available = _extract_tool_names(tools)
        if available:
            return (
                f"Tool '{bad_tool}' is not available. "
                f"Available tools: {', '.join(available)}. "
                "Respond with a valid structured tool call."
            )
        return (
            f"There is no tool named {bad_tool}. "
            "Call a tool (call finish if the work is done)."
        )

    schema_match = _TOOL_VALIDATION_RE.search(err_msg)
    if schema_match:
        tool = schema_match.group("tool")
        errors = (
            schema_match.group("errors_bracket")
            or schema_match.group("errors_plain")
            or ""
        ).strip()
        param_match = re.search(r"/([A-Za-z0-9_.-]+)", errors)
        param = param_match.group(1) if param_match else None
        target_desc = f"parameter '{param}'" if param else "arguments"
        unit_hint = (
            " `timeout_s` is measured in SECONDS (integer 1-300, default 30), "
            "NOT milliseconds. Omit `timeout_s` to use the default."
            if param == "timeout_s"
            else ""
        )
        return (
            f"Tool call validation failed for tool '{tool}' ({target_desc}): {errors}. "
            f"Retry '{tool}' with valid JSON arguments matching its schema.{unit_hint}"
        )

    if code == "output_parse_failed" or has_failed_generation:
        return (
            "Your previous output could not be parsed. "
            "Call a tool (call finish if the work is done) with valid JSON object arguments."
        )
    return (
        f"Your previous tool call was malformed ({err_msg}). "
        "Retry with valid JSON object arguments."
    )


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
            repair_message=_format_tool_validation_feedback(
                "",
                tools,
                code="failed_generation",
                has_failed_generation=True,
            ),
            has_failed_generation=True,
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
    repair_message = _format_tool_validation_feedback(
        err_msg,
        tools,
        code=code,
        has_failed_generation=has_failed_generation,
    )
    return _ToolUseFailedError(
        f"Model API error HTTP {status}: {body[:600]}",
        code=code or "failed_generation",
        failed_generation=failed_generation,
        repair_message=repair_message,
        has_failed_generation=has_failed_generation,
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
    extra_content_store: dict[str, dict[str, Any]] | None = None,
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
        raw_extra = raw_tc.get("extra_content")
        if extra_content_store is not None and tc_id and isinstance(raw_extra, dict):
            extra_content_store[tc_id] = copy.deepcopy(raw_extra)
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
        max_repairs: int = 1,
        base_delay_s: float = 1.0,
        max_wait_s: float = 60.0,
        transport: Transport | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._prices = prices
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._max_repairs = max(0, max_repairs)
        self._base_delay_s = base_delay_s
        self._max_wait_s = max_wait_s
        self._transport = transport or _default_transport
        self._sleep = sleep or time.sleep
        self._tool_call_extra_content: dict[str, dict[str, Any]] = {}

    def _attach_extra_content(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not self._tool_call_extra_content:
            return messages
        patched: list[dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                new_tcs: list[dict[str, Any]] = []
                changed = False
                for tc in msg["tool_calls"]:
                    if isinstance(tc, dict):
                        tc_id = str(tc.get("id") or "")
                        extra = self._tool_call_extra_content.get(tc_id)
                        if extra is not None and "extra_content" not in tc:
                            tc_copy = dict(tc)
                            tc_copy["extra_content"] = copy.deepcopy(extra)
                            new_tcs.append(tc_copy)
                            changed = True
                            continue
                    new_tcs.append(tc)
                if changed:
                    msg_copy = dict(msg)
                    msg_copy["tool_calls"] = new_tcs
                    patched.append(msg_copy)
                    continue
            patched.append(msg)
        return patched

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
            "messages": self._attach_extra_content(messages),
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
            except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
                if attempt < self._max_retries:
                    wait_s = min(self._base_delay_s * (2**attempt), self._max_wait_s)
                    logger.warning(
                        "Retrying model API after network/timeout error (attempt %d/%d, wait=%.2fs): %s",
                        attempt + 1,
                        self._max_retries,
                        wait_s,
                        exc,
                    )
                    self._sleep(wait_s)
                    continue
                raise ServerError(
                    f"Model API network/timeout error after {self._max_retries} retries: {exc}"
                ) from exc

            if status == 429 or 500 <= status < 600:
                if status == 429 and is_daily_quota_error(body):
                    detail = extract_provider_error_detail(body)
                    logger.warning(
                        "Provider daily quota exhausted (HTTP 429): %s",
                        detail,
                    )
                    raise DailyQuotaExceededError(
                        f"Daily quota exhausted (HTTP 429): {detail}",
                        attempts=attempt + 1,
                        detail=detail,
                    )
                if attempt < self._max_retries:
                    wait_s = min(self._base_delay_s * (2**attempt), self._max_wait_s)
                    logger.warning(
                        "Retrying model API after HTTP %d (attempt %d/%d, wait=%.2fs)",
                        status,
                        attempt + 1,
                        self._max_retries,
                        wait_s,
                    )
                    self._sleep(wait_s)
                    continue
                detail = extract_provider_error_detail(body)
                if status == 429:
                    raise RateLimitError(
                        f"Model API failed after {self._max_retries} retries (HTTP 429): {detail}",
                        attempts=self._max_retries + 1,
                        detail=detail,
                    )
                raise ServerError(
                    f"Model API failed after {self._max_retries} retries (HTTP {status}): {detail}"
                )

            if status >= 400:
                if is_context_too_long_error(status, body):
                    detail = extract_provider_error_detail(body)
                    raise ContextTooLongError(
                        f"Model context too long (HTTP {status}): {detail}"
                    )
                tool_use_failed = _parse_tool_use_failed(status, body, tools)
                if tool_use_failed is not None:
                    logger.warning(
                        "Rejected model output: code=%s failed_generation=%s",
                        tool_use_failed.code,
                        tool_use_failed.failed_generation,
                    )
                    raise tool_use_failed
                raise AdapterError(f"Model API error HTTP {status}: {body[:600]}")

            return _parse_reply(
                body,
                model=model,
                prices=self._prices,
                extra_content_store=self._tool_call_extra_content,
            )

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
        current_messages = list(messages)
        for attempt in range(self._max_repairs + 1):
            try:
                return self._send_with_retries(
                    current_messages,
                    tools,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except MalformedToolCallError as exc:
                is_tool_use_failed = isinstance(exc, _ToolUseFailedError)
                if attempt < self._max_repairs:
                    feedback = (
                        exc.repair_message
                        if is_tool_use_failed
                        else (
                            f"Your previous tool call was malformed ({exc}). "
                            "Retry with valid JSON object arguments."
                        )
                    )
                    current_messages = [
                        *current_messages,
                        {"role": "user", "content": feedback},
                    ]
                    continue
                if is_tool_use_failed and exc.has_failed_generation:
                    return ModelReply(
                        text=f"[rejected:{exc.code}] failed_generation={exc.failed_generation}",
                        tool_calls=[],
                        usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0),
                        stop_reason=exc.code,
                    )
                raise
        raise AdapterError("Model API repair loop exited unexpectedly")
