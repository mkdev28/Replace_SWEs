import json
from pathlib import Path
from typing import Any

from backend.harness.context.compaction import (
    PROGRESS_NOTE_HEADER,
    CompactionConfig,
    compact_history,
)


def _make_turn(step: int, path: str, output_size: int = 300) -> list[dict[str, Any]]:
    tc_id = f"tc_{step}"
    return [
        {
            "role": "assistant",
            "content": f"Step {step}",
            "tool_calls": [
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": json.dumps({"path": path}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": tc_id,
            "name": "read",
            "content": "x" * output_size,
        },
    ]


def _base_messages(num_turns: int, output_size: int = 300) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a developer agent."},
        {"role": "user", "content": "Fix the bug across multiple files."},
    ]
    for idx in range(1, num_turns + 1):
        msgs.extend(_make_turn(idx, f"src/file_{idx}.py", output_size=output_size))
    return msgs


def test_compaction_noop_below_threshold() -> None:
    msgs = _base_messages(4, output_size=40)
    cfg = CompactionConfig(context_window_tokens=10_000, trigger_ratio=0.75, keep_recent_turns=2)
    result = compact_history(msgs, config=cfg)
    assert result.compacted is False
    assert result.messages == msgs
    assert result.before_tokens == result.after_tokens


def test_compaction_replaces_old_turns_preserves_prefix_and_pairs(tmp_path: Path) -> None:
    progress_path = tmp_path / ".harness" / "progress.md"
    msgs = _base_messages(10, output_size=400)
    cfg = CompactionConfig(
        context_window_tokens=1_200,
        trigger_ratio=0.75,
        keep_recent_turns=3,
        progress_file=progress_path,
    )
    result = compact_history(msgs, config=cfg, plan_file="1. Read files\n2. Edit app.py")

    assert result.compacted is True
    assert result.dropped_turns == 7
    assert result.kept_turns == 3
    assert result.after_tokens < result.before_tokens
    assert progress_path.exists()
    saved_text = progress_path.read_text(encoding="utf-8")
    assert PROGRESS_NOTE_HEADER in saved_text
    assert "src/file_1.py" in saved_text

    # Stable prefix preserved verbatim
    assert result.messages[:2] == msgs[:2]
    # Progress note inserted right after stable prefix
    assert result.messages[2]["role"] == "user"
    assert result.messages[2]["content"].startswith(PROGRESS_NOTE_HEADER)
    # Last 3 turns (6 messages) kept verbatim and tool_calls/tool pairs intact
    assert result.messages[3:] == msgs[-6:]


def test_compaction_accumulates_across_multiple_rounds(tmp_path: Path) -> None:
    progress_path = tmp_path / "progress.md"
    cfg = CompactionConfig(
        context_window_tokens=1_200,
        trigger_ratio=0.75,
        keep_recent_turns=2,
        progress_file=progress_path,
    )
    msgs = _base_messages(8, output_size=400)
    first = compact_history(msgs, config=cfg)
    assert first.compacted is True

    # Append 5 more heavy turns and compact again
    extended = list(first.messages)
    for idx in range(9, 14):
        extended.extend(_make_turn(idx, f"src/file_{idx}.py", output_size=400))

    second = compact_history(extended, config=cfg)
    assert second.compacted is True
    # Earlier progress from round 1 is carried into round 2
    assert "src/file_1.py" in second.progress_note
    assert "src/file_10.py" in second.progress_note
    assert second.messages[3:] == extended[-4:]
