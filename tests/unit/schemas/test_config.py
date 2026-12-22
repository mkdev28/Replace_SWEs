import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.schemas.config import AgentConfig, Limits

EXAMPLES_DIR = Path(__file__).parent


def test_agent_config_example_json_validates() -> None:
    raw = (EXAMPLES_DIR / "agent_config.json").read_text(encoding="utf-8")
    cfg = AgentConfig.model_validate_json(raw)
    assert cfg.name == "developer"
    assert cfg.model == "cheap-coder"
    assert cfg.escalate_to == "strong-planner"
    assert cfg.limits == Limits()
    assert cfg.tools == ["read", "write", "edit", "search", "run", "finish"]
    assert cfg.checks == ["build", "lint", "tests"]
    assert cfg.output_model == "RunResult"


def test_agent_config_defaults_limits_and_optional_fields() -> None:
    payload = json.dumps(
        {
            "name": "pm",
            "model": "strong-planner",
            "prompt": "prompts/pm.md",
            "tools": ["read", "search", "finish"],
            "permissions": "policies/pm.yaml",
            "output_model": "PMOutput",
        }
    )
    cfg = AgentConfig.model_validate_json(payload)
    assert cfg.escalate_to is None
    assert cfg.checks == []
    assert cfg.limits.max_steps == 30
    assert cfg.limits.token_cap == 200_000
    assert cfg.limits.wall_seconds == 900
    assert cfg.limits.failed_finishes == 3


@pytest.mark.parametrize(
    "bad_limits",
    [
        {"max_steps": 0, "token_cap": 200000, "wall_seconds": 900, "failed_finishes": 3},
        {"max_steps": 30, "token_cap": -1, "wall_seconds": 900, "failed_finishes": 3},
        {"max_steps": 30, "token_cap": 200000, "wall_seconds": 0, "failed_finishes": 3},
        {"max_steps": 30, "token_cap": 200000, "wall_seconds": 900, "failed_finishes": 0},
    ],
)
def test_agent_config_rejects_invalid_limits(bad_limits: dict[str, int]) -> None:
    payload = json.dumps(
        {
            "name": "developer",
            "model": "cheap-coder",
            "prompt": "prompts/developer.md",
            "tools": ["read"],
            "permissions": "policies/developer.yaml",
            "limits": bad_limits,
            "output_model": "RunResult",
        }
    )
    with pytest.raises(ValidationError):
        AgentConfig.model_validate_json(payload)


def test_agent_config_rejects_missing_required_field() -> None:
    payload = json.dumps(
        {
            "name": "developer",
            "model": "cheap-coder",
            "tools": ["read"],
            "permissions": "policies/developer.yaml",
            "output_model": "RunResult",
        }
    )
    with pytest.raises(ValidationError):
        AgentConfig.model_validate_json(payload)
