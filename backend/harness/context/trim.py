import json
import math
from typing import Any


def trim_output(
    text: str,
    *,
    head_chars: int = 2000,
    tail_chars: int = 2000,
) -> str:
    """Keep the head and tail of long output with a truncation notice."""
    if head_chars < 0 or tail_chars < 0:
        raise ValueError("head_chars and tail_chars must be non-negative")
    if len(text) <= head_chars + tail_chars:
        return text
    removed = len(text) - (head_chars + tail_chars)
    head = text[:head_chars] if head_chars > 0 else ""
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    return f"{head}\n... [truncated {removed} chars] ...\n{tail}"


def estimate_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Conservatively estimate prompt token count from serialized JSON length."""
    payload: dict[str, Any] = {"messages": messages}
    if tools:
        payload["tools"] = tools
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return max(1, math.ceil(len(serialized) / 4))


def _index_tool_call_targets(messages: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Map tool_call_id -> (tool_name, file_target_or_empty) from assistant messages."""
    targets: dict[str, tuple[str, str]] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for raw_tc in msg.get("tool_calls") or []:
            if not isinstance(raw_tc, dict):
                continue
            tc_id = str(raw_tc.get("id") or "")
            fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), dict) else {}
            tool_name = str(fn.get("name") or "tool")
            raw_args = fn.get("arguments", "{}")
            args: dict[str, Any] = {}
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        args = parsed
                except json.JSONDecodeError:
                    args = {}
            target = ""
            for key in ("path", "file", "file_path"):
                val = args.get(key)
                if isinstance(val, str) and val.strip():
                    target = val.strip()
                    break
            if tc_id:
                targets[tc_id] = (tool_name, target)
    return targets


def _trimmed_note(tool_name: str, target: str) -> str:
    if target:
        return f"[trimmed {tool_name} result for {target}; read it again if needed]"
    return f"[trimmed {tool_name} result; read it again if needed]"


def trim_tool_history(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    threshold_tokens: int | None,
    keep_recent_tool_calls: int = 3,
    force: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Shorten old tool result contents without deleting messages or splitting pairs.

    Always preserves:
      - system messages
      - the initial task message (first user message)
      - the last `keep_recent_tool_calls` tool results in full
    """
    if threshold_tokens is None and not force:
        return messages, 0
    if not force and threshold_tokens is not None and estimate_tokens(messages, tools) <= threshold_tokens:
        return messages, 0

    first_user_idx: int | None = None
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            first_user_idx = idx
            break

    tool_indices = [
        idx
        for idx, msg in enumerate(messages)
        if msg.get("role") == "tool" and idx != first_user_idx
    ]
    if not tool_indices:
        return messages, 0

    keep_count = max(0, keep_recent_tool_calls)
    protected_tool_indices = set(tool_indices[-keep_count:]) if keep_count > 0 else set()
    targets = _index_tool_call_targets(messages)

    new_messages: list[dict[str, Any]] = []
    trimmed_count = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") == "tool" and idx not in protected_tool_indices:
            tc_id = str(msg.get("tool_call_id") or "")
            mapped_name, target = targets.get(tc_id, ("", ""))
            tool_name = str(msg.get("name") or mapped_name or "tool")
            note = _trimmed_note(tool_name, target)
            old_content = str(msg.get("content") or "")
            if old_content != note and len(old_content) > len(note):
                copied = dict(msg)
                copied["content"] = note
                new_messages.append(copied)
                trimmed_count += 1
                continue
        new_messages.append(msg)

    return new_messages, trimmed_count
