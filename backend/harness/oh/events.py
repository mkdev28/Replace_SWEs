"""Event translation, secret scrubbing, and USD/INR cost tracking for OpenHands runs (M49)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.harness.approvals import scrub_args
from backend.harness.config import ConfigError, load_models
from backend.harness.context.trim import trim_output
from backend.harness.policy.scrub import scrub_secrets
from backend.harness.usage import CostBreakdown, CostMeter, PriceTable, load_prices
from backend.schemas.events import EventKind
from backend.schemas.model import ToolCall, Usage


def resolve_price_model_id(
    model_or_alias: str,
    *,
    models_path: Path = Path("configs/models.yaml"),
) -> str:
    """Resolve a model alias (e.g. 'cheap-coder') to its model_id, or return as-is."""
    try:
        cfg = load_models(models_path)
    except ConfigError:
        return model_name_fallback(model_or_alias)
    spec = cfg.models.get(model_or_alias)
    if spec is not None:
        return spec.model_id
    return model_or_alias


def model_name_fallback(name: str) -> str:
    return name


def _scrub_payload(data: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in data.items():
        if key == "args" and isinstance(value, dict):
            cleaned[key] = scrub_args(value)
        elif isinstance(value, str):
            cleaned[key] = scrub_secrets(value)
        elif isinstance(value, list):
            cleaned[key] = [
                {
                    **item,
                    "args": scrub_args(item["args"]),
                }
                if isinstance(item, dict) and isinstance(item.get("args"), dict)
                else (scrub_secrets(item) if isinstance(item, str) else item)
                for item in value
            ]
        elif isinstance(value, dict):
            cleaned[key] = _scrub_payload(value)
        else:
            cleaned[key] = value
    return cleaned


class OhEventBridge:
    """Emits harness EventKind records and tracks USD/INR cost via CostMeter."""

    def __init__(
        self,
        events: Any,
        *,
        model_name: str,
        token_cap: int | None = None,
        cost_cap_usd: float | None = None,
        prices: PriceTable | None = None,
        prices_path: Path = Path("configs/prices.yaml"),
        models_path: Path = Path("configs/models.yaml"),
    ) -> None:
        self._events = events
        self.model_name = model_name
        self.price_model_id = resolve_price_model_id(model_name, models_path=models_path)
        if prices is None:
            try:
                prices = load_prices(prices_path)
            except ConfigError:
                prices = None
        self.meter: CostMeter | None = (
            CostMeter(prices, token_cap=token_cap, cost_cap_usd=cost_cap_usd)
            if prices is not None
            else None
        )
        self._budget_warning_emitted = False

    def emit(
        self,
        kind: EventKind | str,
        data: dict[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> None:
        if self._events is None:
            return
        payload = _scrub_payload(dict(data) if data else {})
        if step is not None and "step" not in payload:
            payload["step"] = step
        kind_str = kind.value if isinstance(kind, EventKind) else str(kind)
        if callable(self._events):
            self._events(kind_str, payload)
        elif hasattr(self._events, "emit"):
            try:
                self._events.emit(kind_str, payload, step=step)
            except TypeError:
                self._events.emit(kind_str, payload)

    def record_model_call(
        self,
        usage: Usage,
        *,
        step: int,
        text: str = "",
        stop_reason: str = "",
        tool_calls: list[ToolCall] | None = None,
        rejected: bool = False,
    ) -> CostBreakdown | None:
        """Record model_call event with USD/INR cost and emit budget_warning at 80%."""
        breakdown: CostBreakdown | None = None
        if self.meter is not None:
            try:
                breakdown = self.meter.record(usage, self.price_model_id)
            except ConfigError:
                # Model ID not in prices.yaml (e.g. 'fake' in unit tests); track tokens only.
                self.meter.total_input_tokens += usage.input_tokens
                self.meter.total_output_tokens += usage.output_tokens

        payload: dict[str, Any] = {
            "step": step,
            "model": self.model_name,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
        }
        if breakdown is not None:
            payload["cost_usd"] = breakdown.cost_usd
            payload["cost_inr"] = breakdown.cost_inr
        if text:
            payload["text"] = trim_output(text, head_chars=300, tail_chars=200)
        if stop_reason:
            payload["stop_reason"] = stop_reason
        if tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "args": scrub_args(tc.args),
                }
                for tc in tool_calls
            ]
        if rejected:
            payload["rejected"] = True

        self.emit(EventKind.MODEL_CALL, payload, step=step)

        if (
            self.meter is not None
            and self.meter.warning_reached
            and not self._budget_warning_emitted
        ):
            self._budget_warning_emitted = True
            self.emit(
                EventKind.BUDGET_WARNING,
                {
                    "step": step,
                    "total_tokens": self.meter.total_tokens,
                    "token_cap": self.meter.token_cap,
                    "total_cost_usd": self.meter.total_cost_usd,
                    "total_cost_inr": self.meter.total_cost_inr,
                },
                step=step,
            )
        return breakdown
