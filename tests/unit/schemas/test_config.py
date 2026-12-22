import json

import pytest
from pydantic import ValidationError

from backend.schemas.config import AgentConfig


def test_agent_config_validates_h5_11_example_json() -> None:
    payload = json.dumps(
        {
            "name": "developer",
            "model": {"primary": "cheap-coder", "escalate_to": "strong-planner"},
            "prompt": "prompts/developer.md",
            "tools": ["read", "write", "edit", "search", "run", "finish"],
            "permissions": "policies/developer.yaml",
            "limits": {
                "max_steps": 30,
                "token_cap": 200000,
                "wall_seconds": 900,
                "failed_finishes": 3,
            },
            "checks": ["build", "lint", "tests"],
            "output_model": "RunResult",
        }
    )
    cfg = AgentConfig.model_validate_json(payload)
    assert cfg.name == "developer"
    assert cfg.model.primary == "cheap-coder"
    assert cfg.model.escalate_to == "strong-planner"
    assert cfg.limits.max_steps == 30
    assert cfg.tools == ["read", "write", "edit", "search", "run", "finish"]
    assert cfg.checks == ["build", "lint", "tests"]
    assert cfg.output_model == "RunResult"


def test_agent_config_allows_missing_escalate_to_and_empty_checks() -> None:
    payload = json.dumps(
        {
            "name": "pm",
            "model": {"primary": "strong-planner"},
            "prompt": "prompts/pm.md",
            "tools": ["read", "search", "finish"],
            "permissions": "policies/pm.yaml",
            "limits": {
                "max_steps": 15,
                "token_cap": 50000,
                "wall_seconds": 300,
                "failed_finishes": 2,
            },
            "output_model": "PMOutput",
        }
    )
    cfg = AgentConfig.model_validate_json(payload)
    assert cfg.model.escalate_to is None
    assert cfg.checks == []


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
            "model": {"primary": "cheap-coder"},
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
            "model": {"primary": "cheap-coder"},
            "tools": ["read"],
            "permissions": "policies/developer.yaml",
            "limits": {
                "max_steps": 30,
                "token_cap": 200000,
                "wall_seconds": 900,
                "failed_finishes": 3,
            },
            "output_model": "RunResult",
        }
    )
    with pytest.raises(ValidationError):
        AgentConfig.model_validate_json(payload)
