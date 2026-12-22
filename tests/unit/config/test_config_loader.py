import json
from pathlib import Path

import pytest

from backend.harness.config import ConfigError, load_agent_config, load_models


def test_load_repo_developer_config_and_prompt() -> None:
    loaded = load_agent_config(Path("configs/agents/developer.yaml"))
    assert loaded.config.name == "developer"
    assert loaded.primary_model.provider == "groq"
    assert loaded.primary_model.model_id == "llama-3.1-8b-instant"
    assert loaded.escalate_model is not None
    assert loaded.escalate_model.model_id == "llama-3.3-70b-versatile"
    assert "Developer Agent" in loaded.prompt_text


def test_missing_config_file_fails_clearly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(ConfigError, match="Config file not found"):
        load_models(missing)


def test_malformed_config_syntax_fails_clearly(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("{not valid json or yaml: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid"):
        load_models(bad)


def test_invalid_agent_limits_fail_clearly(tmp_path: Path) -> None:
    models_file = tmp_path / "models.yaml"
    models_file.write_text(
        json.dumps({"models": {"cheap-coder": {"provider": "groq", "model_id": "m1"}}}),
        encoding="utf-8",
    )
    agent_file = tmp_path / "agent.yaml"
    agent_file.write_text(
        json.dumps(
            {
                "name": "developer",
                "model": {"primary": "cheap-coder"},
                "prompt": "prompts/developer.md",
                "tools": ["read"],
                "permissions": "policies/developer.yaml",
                "limits": {
                    "max_steps": 0,
                    "token_cap": 1000,
                    "wall_seconds": 60,
                    "failed_finishes": 1,
                },
                "output_model": "RunResult",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Invalid agent config"):
        load_agent_config(agent_file, models_path=models_file, base_dir=tmp_path)


def test_unknown_model_alias_fails_clearly(tmp_path: Path) -> None:
    models_file = tmp_path / "models.yaml"
    models_file.write_text(
        json.dumps({"models": {"cheap-coder": {"provider": "groq", "model_id": "m1"}}}),
        encoding="utf-8",
    )
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("Hello", encoding="utf-8")
    agent_file = tmp_path / "agent.yaml"
    agent_file.write_text(
        json.dumps(
            {
                "name": "developer",
                "model": {"primary": "nonexistent-alias"},
                "prompt": "prompt.md",
                "tools": ["read"],
                "permissions": "policies/developer.yaml",
                "limits": {
                    "max_steps": 10,
                    "token_cap": 1000,
                    "wall_seconds": 60,
                    "failed_finishes": 1,
                },
                "output_model": "RunResult",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Unknown primary model alias 'nonexistent-alias'"):
        load_agent_config(agent_file, models_path=models_file, base_dir=tmp_path)


def test_missing_prompt_file_fails_clearly(tmp_path: Path) -> None:
    models_file = tmp_path / "models.yaml"
    models_file.write_text(
        json.dumps({"models": {"cheap-coder": {"provider": "groq", "model_id": "m1"}}}),
        encoding="utf-8",
    )
    agent_file = tmp_path / "agent.yaml"
    agent_file.write_text(
        json.dumps(
            {
                "name": "developer",
                "model": {"primary": "cheap-coder"},
                "prompt": "does_not_exist.md",
                "tools": ["read"],
                "permissions": "policies/developer.yaml",
                "limits": {
                    "max_steps": 10,
                    "token_cap": 1000,
                    "wall_seconds": 60,
                    "failed_finishes": 1,
                },
                "output_model": "RunResult",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Prompt file not found"):
        load_agent_config(agent_file, models_path=models_file, base_dir=tmp_path)
