from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.harness.context.builder import _group_turns
from backend.harness.context.trim import estimate_tokens, trim_output

PROGRESS_NOTE_HEADER = "## Progress Note (Compacted History)"
DEFAULT_COMPACTION_WINDOW_TOKENS = 6000


class CompactionConfig(BaseModel):
    """Configuration for H5.6 context compaction and progress-note persistence."""

    context_window_tokens: int = Field(default=DEFAULT_COMPACTION_WINDOW_TOKENS, gt=0)
    trigger_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    keep_recent_turns: int = Field(default=6, ge=1)
    progress_file: Path | str | None = None
    max_note_chars: int = Field(default=4_000, gt=0)


class CompactionResult(BaseModel):
    """Outcome of a single `compact_history` pass."""

    compacted: bool
    messages: list[dict[str, Any]]
    dropped_turns: int = 0
    kept_turns: int = 0
    before_tokens: int
    after_tokens: int
    progress_note: str = ""
    progress_file: str | None = None


def read_plan_file(path: Path | str) -> str:
    """Read a plan or progress-note file if it exists, else return empty string."""
    target = Path(path)
    if not target.exists():
        return ""
    return target.read_text(encoding="utf-8")


def write_plan_file(path: Path | str, content: str) -> Path:
    """Persist a plan or progress-note file, creating parent directories as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _split_prefix_and_body(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Preserve leading system messages and the initial user task message."""
    if not messages:
        return [], []
    idx = 0
    n = len(messages)
    while idx < n and messages[idx].get("role") == "system":
        idx += 1
    if idx < n and messages[idx].get("role") == "user":
        idx += 1
    return list(messages[:idx]), list(messages[idx:])


def _extract_tc_summary(raw_tc: dict[str, Any]) -> str:
    fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), dict) else {}
    name = str(fn.get("name") or "tool")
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
    for key in ("path", "file", "file_path", "pattern", "command", "cmd"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            short = val.strip().replace("\n", " ")[:60]
            return f"{name}({key}={short})"
    return name


def _summarize_single_turn(turn: list[dict[str, Any]]) -> str:
    actions: list[str] = []
    errors = 0
    for msg in turn:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    actions.append(_extract_tc_summary(tc))
            if not actions and msg.get("content"):
                snippet = str(msg["content"]).strip().replace("\n", " ")[:80]
                actions.append(f"assistant: {snippet}")
        elif role == "tool":
            content = str(msg.get("content") or "")
            if '"ok": false' in content or '"ok":false' in content or "error" in content.lower()[:80]:
                errors += 1
        elif role == "user" and msg.get("content"):
            snippet = str(msg["content"]).strip().replace("\n", " ")[:80]
            actions.append(f"user: {snippet}")
    summary = ", ".join(actions) if actions else "step"
    if errors:
        summary += f" [{errors} error(s)]"
    return summary


def summarize_turns(
    turns: list[list[dict[str, Any]]],
    *,
    prior_note: str = "",
    plan_file: str = "",
    max_chars: int = 4_000,
) -> str:
    """Build a compact progress note from older turns and any prior progress note."""
    carried_lines: list[str] = []
    if prior_note.strip():
        carried_lines.append(prior_note.strip())

    step_bullets: list[str] = []
    for turn in turns:
        if (
            len(turn) == 1
            and turn[0].get("role") == "user"
            and str(turn[0].get("content") or "").startswith(PROGRESS_NOTE_HEADER)
        ):
            body = str(turn[0]["content"])[len(PROGRESS_NOTE_HEADER) :].strip()
            if body:
                carried_lines.append(body)
            continue
        step_bullets.append(f"- {_summarize_single_turn(turn)}")

    sections: list[str] = []
    if plan_file.strip():
        sections.append(f"### Plan\n{plan_file.strip()}")
    if carried_lines:
        sections.append("\n".join(carried_lines))
    if step_bullets:
        sections.append("### Compacted Steps\n" + "\n".join(step_bullets))

    combined = "\n\n".join(sections).strip()
    if len(combined) > max_chars:
        head = max_chars // 3
        tail = max_chars - head
        combined = trim_output(combined, head_chars=head, tail_chars=tail)
    return combined


def compact_history(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    config: CompactionConfig,
    plan_file: str = "",
) -> CompactionResult:
    """Replace older turns with a progress note when tokens exceed `trigger_ratio`."""
    before_tokens = estimate_tokens(messages, tools)
    threshold = int(config.context_window_tokens * config.trigger_ratio)
    if before_tokens <= threshold:
        return CompactionResult(
            compacted=False,
            messages=messages,
            before_tokens=before_tokens,
            after_tokens=before_tokens,
        )

    prefix, body = _split_prefix_and_body(messages)
    turns = _group_turns(body)
    if len(turns) <= config.keep_recent_turns:
        return CompactionResult(
            compacted=False,
            messages=messages,
            kept_turns=len(turns),
            before_tokens=before_tokens,
            after_tokens=before_tokens,
        )

    old_turns = turns[: -config.keep_recent_turns]
    recent_turns = turns[-config.keep_recent_turns :]
    note = summarize_turns(
        old_turns,
        plan_file=plan_file,
        max_chars=config.max_note_chars,
    )

    written_path: str | None = None
    if config.progress_file is not None:
        saved = write_plan_file(config.progress_file, f"{PROGRESS_NOTE_HEADER}\n{note}\n")
        written_path = str(saved)

    note_message: dict[str, Any] = {
        "role": "user",
        "content": f"{PROGRESS_NOTE_HEADER}\n{note}",
    }
    new_messages: list[dict[str, Any]] = [
        *prefix,
        note_message,
        *[msg for turn in recent_turns for msg in turn],
    ]
    after_tokens = estimate_tokens(new_messages, tools)
    return CompactionResult(
        compacted=True,
        messages=new_messages,
        dropped_turns=len(old_turns),
        kept_turns=len(recent_turns),
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        progress_note=note,
        progress_file=written_path,
    )
