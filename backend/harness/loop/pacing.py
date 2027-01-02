import time
from collections.abc import Callable
from dataclasses import dataclass

WINDOW_SECONDS = 60.0


class OversizedCallError(RuntimeError):
    """Raised when a single model call exceeds a per-minute limit even with an empty window."""


@dataclass
class _UsageEntry:
    ts: float
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class PacingTicket:
    """Handle returned by ModelPacer.acquire so callers can replace estimate with real usage."""

    model_id: str
    waited_s: float
    estimated_input_tokens: int
    estimated_output_tokens: int
    _entry: _UsageEntry | None = None


class ModelPacer:
    """Rolling 60-second TPM/ITPM pacer with optional per-step minimum delay.

    Designed to be shared across tasks in a batch so rolling usage carries over.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window_seconds: float = WINDOW_SECONDS,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._window_seconds = window_seconds
        self._entries: dict[str, list[_UsageEntry]] = {}
        self._last_call_finished_at: dict[str, float] = {}
        self._last_output_tokens: dict[str, int] = {}
        self._total_paused_s = 0.0
        self._pending_paused_s = 0.0

    @property
    def total_paused_s(self) -> float:
        return self._total_paused_s

    def pop_paused_seconds(self) -> float:
        """Return and clear wait time accumulated since the last pop."""
        paused = self._pending_paused_s
        self._pending_paused_s = 0.0
        return paused

    def record_external_wait(self, seconds: float) -> None:
        """Account for external waits (e.g. HTTP 429 Retry-After sleeps) excluded from wall time."""
        if seconds > 0:
            self._total_paused_s += seconds
            self._pending_paused_s += seconds

    def reset_run_output_guess(self, model_id: str) -> None:
        """Reset per-run last output token tracking at the start of a new task run."""
        self._last_output_tokens.pop(model_id, None)
        self._last_call_finished_at.pop(model_id, None)

    def estimate_output_tokens(
        self,
        model_id: str,
        *,
        output_reserve_tokens: int,
        max_tokens: int,
    ) -> int:
        last_out = self._last_output_tokens.get(model_id, 0)
        guess = max(max(0, output_reserve_tokens), max(0, last_out))
        return min(max(0, max_tokens), guess)

    @staticmethod
    def clamp_output_budget(
        *,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        max_tokens: int,
        output_reserve_tokens: int,
        tokens_per_minute: int | None,
    ) -> tuple[int, int]:
        """Clamp (est_out, call_max_tokens) to remaining TPM budget when >= output_reserve."""
        if tokens_per_minute is None:
            return estimated_output_tokens, max_tokens
        remaining = tokens_per_minute - estimated_input_tokens
        if remaining >= max(0, output_reserve_tokens) and (
            estimated_input_tokens + estimated_output_tokens > tokens_per_minute
            or estimated_input_tokens + max_tokens > tokens_per_minute
        ):
            clamped_max = min(max_tokens, remaining)
            clamped_out = min(estimated_output_tokens, clamped_max)
            return clamped_out, clamped_max
        return estimated_output_tokens, max_tokens

    def _prune(self, model_id: str, now: float) -> list[_UsageEntry]:
        entries = self._entries.setdefault(model_id, [])
        cutoff = now - self._window_seconds
        kept = [e for e in entries if e.ts > cutoff]
        self._entries[model_id] = kept
        return kept

    def _wait_for_limit(
        self,
        entries: list[_UsageEntry],
        *,
        now: float,
        needed: int,
        limit: int | None,
        use_input_only: bool,
        kind_label: str,
    ) -> float:
        if limit is None:
            return 0.0
        if needed > limit:
            raise OversizedCallError(
                f"Single model call estimate ({needed} {kind_label} tokens) exceeds "
                f"per-minute limit ({limit} {kind_label} tokens) even after trimming."
            )
        used = sum(e.input_tokens if use_input_only else e.total_tokens for e in entries)
        if used + needed <= limit:
            return 0.0
        ordered = sorted(entries, key=lambda e: e.ts)
        freed = 0
        for entry in ordered:
            freed += entry.input_tokens if use_input_only else entry.total_tokens
            if (used - freed) + needed <= limit:
                return max(0.0, (entry.ts + self._window_seconds) - now)
        return 0.0

    def compute_pacing_wait(
        self,
        model_id: str,
        *,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        tokens_per_minute: int | None = None,
        input_tokens_per_minute: int | None = None,
    ) -> float:
        now = self._clock()
        entries = self._prune(model_id, now)
        total_wait = self._wait_for_limit(
            entries,
            now=now,
            needed=estimated_input_tokens + estimated_output_tokens,
            limit=tokens_per_minute,
            use_input_only=False,
            kind_label="total",
        )
        input_wait = self._wait_for_limit(
            entries,
            now=now,
            needed=estimated_input_tokens,
            limit=input_tokens_per_minute,
            use_input_only=True,
            kind_label="input",
        )
        return max(total_wait, input_wait)

    def acquire(
        self,
        model_id: str,
        *,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        tokens_per_minute: int | None = None,
        input_tokens_per_minute: int | None = None,
        step_delay_s: float = 0.0,
    ) -> PacingTicket:
        now = self._clock()
        pacing_wait = self.compute_pacing_wait(
            model_id,
            estimated_input_tokens=estimated_input_tokens,
            estimated_output_tokens=estimated_output_tokens,
            tokens_per_minute=tokens_per_minute,
            input_tokens_per_minute=input_tokens_per_minute,
        )
        step_wait = 0.0
        if step_delay_s > 0 and model_id in self._last_call_finished_at:
            step_wait = max(0.0, (self._last_call_finished_at[model_id] + step_delay_s) - now)
        wait_s = max(pacing_wait, step_wait)
        if wait_s > 0:
            self._sleep(wait_s)
            self._total_paused_s += wait_s
            self._pending_paused_s += wait_s

        send_ts = self._clock()
        entries = self._prune(model_id, send_ts)
        entry: _UsageEntry | None = None
        if tokens_per_minute is not None or input_tokens_per_minute is not None:
            entry = _UsageEntry(
                ts=send_ts,
                input_tokens=max(0, estimated_input_tokens),
                output_tokens=max(0, estimated_output_tokens),
            )
            entries.append(entry)
        return PacingTicket(
            model_id=model_id,
            waited_s=wait_s,
            estimated_input_tokens=estimated_input_tokens,
            estimated_output_tokens=estimated_output_tokens,
            _entry=entry,
        )

    def release(
        self,
        ticket: PacingTicket,
        *,
        actual_input_tokens: int,
        actual_output_tokens: int,
    ) -> None:
        now = self._clock()
        if ticket._entry is not None:
            ticket._entry.input_tokens = max(0, actual_input_tokens)
            ticket._entry.output_tokens = max(0, actual_output_tokens)
        self._last_call_finished_at[ticket.model_id] = now
        self._last_output_tokens[ticket.model_id] = max(0, actual_output_tokens)
