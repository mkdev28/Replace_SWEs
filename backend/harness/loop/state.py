from dataclasses import dataclass, field
from typing import Any

from backend.schemas.model import Usage


@dataclass
class LoopState:
    """Mutable in-memory state for a single run_agent execution."""

    run_id: str
    task_id: str
    started_at: float
    messages: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    nudges: int = 0
    consecutive_nudges: int = 0
    failed_finishes: int = 0
    last_error: str | None = None
    consecutive_same_error: int = 0
    seen_call_ids: set[str] = field(default_factory=set)
    call_result_counts: dict[str, int] = field(default_factory=dict)
    consecutive_no_progress: int = 0
    changed_files: list[str] = field(default_factory=list)
    completed_by: str = "none"
    paused_seconds: float = 0.0
    total_cost_usd: float = 0.0
    budget_warned: bool = False

    def record_usage(self, usage: Usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.total_tokens += usage.input_tokens + usage.output_tokens
        self.total_cost_usd += usage.cost_usd

    def record_error(self, error: str) -> None:
        normalized = error.strip()
        if normalized and normalized == self.last_error:
            self.consecutive_same_error += 1
        else:
            self.last_error = normalized
            self.consecutive_same_error = 1 if normalized else 0

    def clear_error(self) -> None:
        self.last_error = None
        self.consecutive_same_error = 0

    def record_call_result(self, signature: str) -> int:
        count = self.call_result_counts.get(signature, 0) + 1
        self.call_result_counts[signature] = count
        return count

    def reset_no_progress(self) -> None:
        self.consecutive_no_progress = 0

    def invalidate_read_signatures(self, rel_path: str) -> None:
        norm = rel_path.strip().replace("\\", "/")
        norm = norm.removeprefix("./")
        prefix = f"read:{norm}:"
        for key in [k for k in self.call_result_counts if k.startswith(prefix)]:
            del self.call_result_counts[key]
