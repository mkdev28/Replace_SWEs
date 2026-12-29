from typing import Any

from backend.harness.loop.state import LoopState
from backend.schemas.config import Limits


def check_limits(state: LoopState, limits: Limits, now: float) -> str | None:
    """Return a limit reason if any H5.1/H5.9 limit is reached, otherwise None."""
    if state.steps >= limits.max_steps:
        return f"max_steps limit reached ({state.steps}/{limits.max_steps})"
    if state.total_tokens >= limits.token_cap:
        return f"token_cap limit reached ({state.total_tokens}/{limits.token_cap})"
    if limits.cost_cap_usd is not None and state.total_cost_usd >= limits.cost_cap_usd:
        return (
            f"cost_cap_usd limit reached "
            f"(${state.total_cost_usd:.6f}/${limits.cost_cap_usd:.6f})"
        )
    elapsed = max(0.0, (now - state.started_at) - state.paused_seconds)
    if elapsed >= limits.wall_seconds:
        return f"wall_seconds limit reached ({elapsed:.1f}s/{limits.wall_seconds}s)"
    if state.failed_finishes >= limits.failed_finishes:
        return (
            f"failed_finishes limit reached "
            f"({state.failed_finishes}/{limits.failed_finishes})"
        )
    if state.consecutive_same_error >= 2:
        return f"repeated_error limit reached: {state.last_error}"
    return None


def check_budget_warning(state: LoopState, limits: Limits) -> dict[str, Any] | None:
    """Return budget_warning payload once when tokens or cost reach >=80% of cap."""
    if state.budget_warned:
        return None
    token_warn = limits.token_cap > 0 and state.total_tokens >= 0.8 * limits.token_cap
    cost_warn = (
        limits.cost_cap_usd is not None
        and limits.cost_cap_usd > 0
        and state.total_cost_usd >= 0.8 * limits.cost_cap_usd
    )
    if not (token_warn or cost_warn):
        return None
    payload: dict[str, Any] = {
        "step": state.steps,
        "tokens_used": state.total_tokens,
        "token_cap": limits.token_cap,
        "cost_usd": state.total_cost_usd,
    }
    if limits.cost_cap_usd is not None:
        payload["cost_cap_usd"] = limits.cost_cap_usd
    return payload


def remaining_max_tokens(
    state: LoopState,
    limits: Limits,
    requested_max_tokens: int,
    min_call_tokens: int = 16,
) -> int | None:
    """Return max_tokens clamped to remaining token_cap, or None if too few remain."""
    remaining = limits.token_cap - state.total_tokens
    if remaining < min_call_tokens:
        return None
    return min(requested_max_tokens, remaining)
