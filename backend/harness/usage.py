from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from backend.harness.config import ConfigError, _parse_config_file
from backend.schemas.model import Usage


class ModelPrice(BaseModel):
    """Per-1M-token USD pricing for one model ID."""

    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)


class PriceTable(BaseModel):
    """Model price table in USD with USD-to-INR conversion rate (H10)."""

    usd_to_inr: float = Field(gt=0.0, default=95.0)
    models: dict[str, ModelPrice] = Field(min_length=1)


class CostBreakdown(BaseModel):
    """Computed token and currency cost for a single call."""

    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cost_inr: float


def load_prices(path: Path = Path("configs/prices.yaml")) -> PriceTable:
    """Load and validate the model price table."""
    data = _parse_config_file(path)
    try:
        return PriceTable.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid price table in {path}: {exc}") from exc


def calculate_call_cost(usage: Usage, model: str, prices: PriceTable) -> CostBreakdown:
    """Calculate USD and INR cost for a single model call from `prices`."""
    price = prices.models.get(model)
    if price is None:
        raise ConfigError(f"No price entry found for model '{model}'")

    cost_usd = (
        usage.input_tokens * price.input_per_1m_usd
        + usage.output_tokens * price.output_per_1m_usd
    ) / 1_000_000
    cost_inr = cost_usd * prices.usd_to_inr
    return CostBreakdown(
        model=model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=cost_usd,
        cost_inr=cost_inr,
    )


def format_cost(cost_usd: float, cost_inr: float) -> str:
    """Format cost in both dollars and rupees."""
    return f"${cost_usd:.6f} (₹{cost_inr:.4f})"


class CostMeter:
    """Accumulates token and USD/INR cost across a run and checks 80% budget warnings."""

    def __init__(
        self,
        prices: PriceTable,
        *,
        token_cap: int | None = None,
        cost_cap_usd: float | None = None,
    ) -> None:
        self.prices = prices
        self.token_cap = token_cap
        self.cost_cap_usd = cost_cap_usd
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.total_cost_inr = 0.0
        self.calls: list[CostBreakdown] = []

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def warning_reached(self) -> bool:
        token_warn = (
            self.token_cap is not None
            and self.token_cap > 0
            and self.total_tokens >= 0.8 * self.token_cap
        )
        cost_warn = (
            self.cost_cap_usd is not None
            and self.cost_cap_usd > 0
            and self.total_cost_usd >= 0.8 * self.cost_cap_usd
        )
        return token_warn or cost_warn

    def record(self, usage: Usage, model: str) -> CostBreakdown:
        breakdown = calculate_call_cost(usage, model, self.prices)
        self.calls.append(breakdown)
        self.total_input_tokens += breakdown.input_tokens
        self.total_output_tokens += breakdown.output_tokens
        self.total_cost_usd += breakdown.cost_usd
        self.total_cost_inr += breakdown.cost_inr
        return breakdown

    def summary(self) -> str:
        return format_cost(self.total_cost_usd, self.total_cost_inr)
