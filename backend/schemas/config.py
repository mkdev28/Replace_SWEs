from pydantic import BaseModel, Field


class ModelSelection(BaseModel):
    """Primary and optional escalation model aliases (H5.11)."""

    primary: str = Field(min_length=1)
    escalate_to: str | None = None


class AgentLimits(BaseModel):
    """Execution and budget limits for an agent run (H5.11)."""

    max_steps: int = Field(gt=0)
    token_cap: int = Field(gt=0)
    wall_seconds: int = Field(gt=0)
    failed_finishes: int = Field(ge=1)


class AgentConfig(BaseModel):
    """Per-agent configuration contract matching H5.11."""

    name: str = Field(min_length=1)
    model: ModelSelection
    prompt: str = Field(min_length=1)
    tools: list[str]
    permissions: str = Field(min_length=1)
    limits: AgentLimits
    checks: list[str] = Field(default_factory=list)
    output_model: str = Field(min_length=1)
