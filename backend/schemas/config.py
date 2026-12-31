from pydantic import BaseModel, Field

from backend.schemas import CONTRACT_VERSION


class Limits(BaseModel):
    """Execution and budget limits for an agent run (H5.1, H5.11, addendum)."""

    max_steps: int = Field(default=30, gt=0)
    token_cap: int = Field(default=200_000, gt=0)
    wall_seconds: int = Field(default=900, gt=0)
    failed_finishes: int = Field(default=3, ge=1)
    cost_cap_usd: float | None = Field(default=None, gt=0)


class AgentConfig(BaseModel):
    """Per-agent configuration contract matching addendum §1 and ADR-B002."""

    schema_version: str = CONTRACT_VERSION
    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    escalate_to: str | None = None
    prompt: str = Field(min_length=1)
    tools: list[str]
    permissions: str = Field(min_length=1)
    limits: Limits = Field(default_factory=Limits)
    checks: list[str] = Field(default_factory=list)
    output_model: str = Field(min_length=1)
