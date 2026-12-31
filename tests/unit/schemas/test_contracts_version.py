import json

from backend.schemas import CONTRACT_VERSION
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import Event, EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunResult
from backend.schemas.sandbox import CheckResult, ExecResult
from backend.schemas.tool import ToolResult


def test_contract_version_is_1_0_0() -> None:
    assert CONTRACT_VERSION == "1.0.0"


def test_default_schema_version_and_backwards_compatible_parsing() -> None:
    cfg = AgentConfig.model_validate_json(
        json.dumps(
            {
                "name": "developer",
                "model": "cheap-coder",
                "prompt": "prompts/developer.md",
                "tools": ["read", "finish"],
                "permissions": "policies/developer.yaml",
                "output_model": "CliFinishOutput",
            }
        )
    )
    assert cfg.schema_version == CONTRACT_VERSION

    ev = Event.model_validate_json(
        json.dumps(
            {
                "run_id": "r1",
                "step": 0,
                "ts": "2026-01-01T00:00:00Z",
                "project_id": "p1",
                "kind": EventKind.SESSION_STARTED,
            }
        )
    )
    assert ev.schema_version == CONTRACT_VERSION

    rr = RunResult.model_validate_json(
        json.dumps({"task_id": "t1", "status": "done", "run_id": "r1"})
    )
    assert rr.schema_version == CONTRACT_VERSION

    tc = ToolCall.model_validate_json(json.dumps({"id": "c1", "name": "read", "args": {}}))
    assert tc.schema_version == CONTRACT_VERSION

    usage = Usage.model_validate_json(json.dumps({"input_tokens": 10, "output_tokens": 5}))
    assert usage.schema_version == CONTRACT_VERSION

    reply = ModelReply.model_validate_json(
        json.dumps({"usage": {"input_tokens": 10, "output_tokens": 5}})
    )
    assert reply.schema_version == CONTRACT_VERSION

    tr = ToolResult.model_validate_json(json.dumps({"ok": True, "output": "ok"}))
    assert tr.schema_version == CONTRACT_VERSION

    dec = Decision.model_validate_json(json.dumps({"action": "allow"}))
    assert dec.schema_version == CONTRACT_VERSION

    ex = ExecResult.model_validate_json(
        json.dumps({"exit_code": 0, "stdout": "", "stderr": ""})
    )
    assert ex.schema_version == CONTRACT_VERSION

    chk = CheckResult.model_validate_json(
        json.dumps({"name": "pytest", "passed": True, "output": "ok"})
    )
    assert chk.schema_version == CONTRACT_VERSION


def test_frozen_field_name_snapshots() -> None:
    expected = {
        Limits: ["max_steps", "token_cap", "wall_seconds", "failed_finishes", "cost_cap_usd"],
        AgentConfig: [
            "schema_version",
            "name",
            "model",
            "escalate_to",
            "prompt",
            "tools",
            "permissions",
            "limits",
            "checks",
            "output_model",
        ],
        Event: ["schema_version", "run_id", "step", "ts", "project_id", "kind", "data"],
        RunResult: [
            "schema_version",
            "task_id",
            "status",
            "branch",
            "commit",
            "changed_files",
            "summary",
            "tokens_used",
            "run_id",
            "reason",
        ],
        ToolCall: ["schema_version", "id", "name", "args"],
        Usage: ["schema_version", "input_tokens", "output_tokens", "cost_usd"],
        ModelReply: ["schema_version", "text", "tool_calls", "usage", "stop_reason"],
        ToolResult: ["schema_version", "ok", "output"],
        Decision: ["schema_version", "action", "reason"],
        ExecResult: [
            "schema_version",
            "exit_code",
            "stdout",
            "stderr",
            "timed_out",
            "duration_s",
        ],
        CheckResult: ["schema_version", "name", "passed", "output"],
    }
    for model_cls, fields in expected.items():
        assert list(model_cls.model_fields.keys()) == fields
