import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from backend.schemas.config import AgentConfig


class ConfigError(Exception):
    """Raised when a configuration or prompt file cannot be loaded or validated."""


class ModelSpec(BaseModel):
    """Concrete provider model behind a configuration alias."""

    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    max_tokens: int = Field(gt=0, default=8192)
    tokens_per_minute: int | None = Field(default=None, gt=0)
    input_tokens_per_minute: int | None = Field(default=None, gt=0)
    output_reserve_tokens: int = Field(default=256, ge=0)
    trim_threshold_tokens: int | None = Field(default=None, gt=0)
    keep_recent_tool_calls: int = Field(default=3, ge=0)


class ModelsConfig(BaseModel):
    """Mapping from model alias names (e.g. cheap-coder) to ModelSpec."""

    models: dict[str, ModelSpec] = Field(min_length=1)


class LoadedAgentConfig(BaseModel):
    """Validated agent configuration with resolved models and prompt text."""

    config: AgentConfig
    primary_model: ModelSpec
    escalate_model: ModelSpec | None = None
    prompt_text: str


def _parse_config_file(path: Path) -> dict[str, Any]:
    """Read a YAML or JSON config file into a dict, failing clearly on errors."""
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        raise ConfigError(f"Config file is empty: {path}")

    data: Any
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid config syntax in {path}: {exc}") from exc
    else:
        try:
            data = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML syntax in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must decode to a mapping/object")
    return data


def load_models(path: Path = Path("configs/models.yaml")) -> ModelsConfig:
    """Load and validate the model-alias table."""
    data = _parse_config_file(path)
    try:
        return ModelsConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid models config in {path}: {exc}") from exc


def load_prompt(path: Path) -> str:
    """Load a non-empty prompt file."""
    if not path.exists():
        raise ConfigError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ConfigError(f"Prompt file is empty: {path}")
    return text


def load_agent_config(
    agent_path: Path,
    *,
    models_path: Path = Path("configs/models.yaml"),
    base_dir: Path | None = None,
) -> LoadedAgentConfig:
    """Load an agent config, validate its model aliases, and read its prompt."""
    data = _parse_config_file(agent_path)
    try:
        agent_cfg = AgentConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid agent config in {agent_path}: {exc}") from exc

    models_cfg = load_models(models_path)
    primary = models_cfg.models.get(agent_cfg.model)
    if primary is None:
        raise ConfigError(
            f"Unknown primary model alias '{agent_cfg.model}' "
            f"in {agent_path} (not found in {models_path})"
        )

    escalate: ModelSpec | None = None
    if agent_cfg.escalate_to is not None:
        escalate = models_cfg.models.get(agent_cfg.escalate_to)
        if escalate is None:
            raise ConfigError(
                f"Unknown escalate_to model alias '{agent_cfg.escalate_to}' "
                f"in {agent_path} (not found in {models_path})"
            )

    root = base_dir if base_dir is not None else Path(".")
    prompt_path = Path(agent_cfg.prompt)
    if not prompt_path.is_absolute():
        prompt_path = root / prompt_path
    prompt_text = load_prompt(prompt_path)

    return LoadedAgentConfig(
        config=agent_cfg,
        primary_model=primary,
        escalate_model=escalate,
        prompt_text=prompt_text,
    )
