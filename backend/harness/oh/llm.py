"""OpenHands LLM subclass delegating to our ModelAdapter.call(...) (M49)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from litellm import Choices, ModelResponse
from litellm.types.utils import Message as LiteLLMMessage
from openhands.sdk.llm import LLM, LLMResponse, Message, TextContent
from openhands.sdk.llm.message import MessageToolCall
from openhands.sdk.llm.utils.metrics import MetricsSnapshot, TokenUsage
from openhands.sdk.tool import ToolDefinition
from pydantic import PrivateAttr

from backend.schemas.model import ModelReply

_REJECTED_STOP_REASONS = frozenset(
    {"tool_use_failed", "output_parse_failed", "failed_generation"}
)


def is_rejected_reply(reply: ModelReply) -> bool:
    """Return True when a ModelReply represents a provider-rejected generation."""
    if reply.stop_reason in _REJECTED_STOP_REASONS:
        return True
    return (reply.text or "").lstrip().startswith("[rejected:")


class ProviderRejectedReplyError(RuntimeError):
    """Raised by HarnessLLM when a provider rejects generation (triggers nudge/retry)."""

    def __init__(self, reply: ModelReply) -> None:
        self.reply = reply
        reason = f"Provider rejected response ({reply.stop_reason or 'rejected'})"
        super().__init__(reason)


class LimitReachedError(RuntimeError):
    """Raised by HarnessLLM when a harness limit is reached before the next model call."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _oh_messages_to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        texts = [
            getattr(c, "text", "")
            for c in (msg.content or [])
            if getattr(c, "text", "")
        ]
        content_str = "\n".join(texts)
        item: dict[str, Any] = {"role": msg.role, "content": content_str}
        if msg.tool_calls:
            item["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in msg.tool_calls
            ]
        if getattr(msg, "tool_call_id", None):
            item["tool_call_id"] = msg.tool_call_id
        if getattr(msg, "name", None):
            item["name"] = msg.name
        converted.append(item)
    return converted


class HarnessLLM(LLM):
    """OpenHands LLM implementation that delegates every call to ctx.model.call(...)."""

    _adapter: Any = PrivateAttr()
    _target_model: str = PrivateAttr()
    _max_tokens_fn: Callable[[], int | None] | None = PrivateAttr(default=None)
    _on_reply: Callable[[ModelReply, float], None] | None = PrivateAttr(default=None)
    _before_call: Callable[[], None] | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        adapter: Any,
        model_name: str,
        max_tokens: int = 4096,
        max_tokens_fn: Callable[[], int | None] | None = None,
        on_reply: Callable[[ModelReply, float], None] | None = None,
        before_call: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            model=model_name,
            max_output_tokens=max_tokens,
            usage_id="harness",
            native_tool_calling=True,
        )
        self._adapter = adapter
        self._target_model = model_name
        self._max_tokens_fn = max_tokens_fn
        self._on_reply = on_reply
        self._before_call = before_call

    def uses_responses_api(self) -> bool:
        return False

    def completion(
        self,
        messages: list[Message],
        tools: Sequence[ToolDefinition] | None = None,
        add_security_risk_prediction: bool = False,
        on_token: Any = None,
        call_context: Any = None,
        *,
        add_summary: bool = True,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._before_call is not None:
            self._before_call()

        oai_messages = _oh_messages_to_openai(messages)
        oai_tools: list[dict[str, Any]] | None = None
        if tools:
            oai_tools = [
                dict(
                    td.to_openai_tool(
                        add_security_risk_prediction=add_security_risk_prediction,
                        add_summary=add_summary,
                    )
                )
                for td in tools
            ]

        call_max_tokens = self.max_output_tokens or 4096
        if self._max_tokens_fn is not None:
            remaining = self._max_tokens_fn()
            if remaining is not None:
                call_max_tokens = remaining

        reply: ModelReply = self._adapter.call(
            oai_messages,
            tools=oai_tools,
            max_tokens=call_max_tokens,
            model=self._target_model,
        )

        paused_s = 0.0
        if hasattr(self._adapter, "pop_paused_seconds"):
            paused_s = float(self._adapter.pop_paused_seconds())

        if self._on_reply is not None:
            self._on_reply(reply, paused_s)

        if is_rejected_reply(reply):
            raise ProviderRejectedReplyError(reply)

        oh_tool_calls = [
            MessageToolCall(
                id=tc.id,
                name=tc.name,
                arguments=json.dumps(tc.args),
                origin="completion",
            )
            for tc in reply.tool_calls
        ]
        oh_content = [TextContent(text=reply.text)] if reply.text else []
        oh_msg = Message(
            role="assistant",
            content=oh_content,
            tool_calls=oh_tool_calls,
        )

        raw_msg_dict: dict[str, Any] = {
            "role": "assistant",
            "content": reply.text or "",
        }
        if oh_tool_calls:
            raw_msg_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in oh_tool_calls
            ]
        raw_response = ModelResponse(
            id="harness-response",
            choices=[
                Choices(
                    message=LiteLLMMessage(**raw_msg_dict),
                    index=0,
                    finish_reason=reply.stop_reason or "stop",
                )
            ],
            created=0,
            model=self._target_model,
            object="chat.completion",
        )
        metrics = MetricsSnapshot(
            model_name=self._target_model,
            accumulated_cost=0.0,
            max_budget_per_task=None,
            accumulated_token_usage=TokenUsage(
                model=self._target_model,
                prompt_tokens=reply.usage.input_tokens,
                completion_tokens=reply.usage.output_tokens,
            ),
        )
        return LLMResponse(
            message=oh_msg,
            metrics=metrics,
            raw_response=raw_response,
        )
