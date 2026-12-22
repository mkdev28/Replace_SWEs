from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.schemas.model import ToolCall
from backend.schemas.policy import Decision, Policy

EXAMPLES_DIR = Path(__file__).parent


class _FakePolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        if call.name == "read":
            return Decision(action="allow")
        return Decision(action="deny", reason=f"{agent} cannot run {call.name}")


def test_decision_example_validates() -> None:
    raw = (EXAMPLES_DIR / "decision.json").read_text(encoding="utf-8")
    obj = Decision.model_validate_json(raw)
    assert obj.action == "ask"
    assert obj.reason == "git push requires human approval"
    assert Decision.model_validate_json(obj.model_dump_json()) == obj


def test_decision_defaults_and_validation() -> None:
    default_decision = Decision(action="allow")
    assert default_decision.reason == ""

    with pytest.raises(ValidationError):
        Decision.model_validate({"action": "maybe"})
    with pytest.raises(ValidationError):
        Decision.model_validate({})


def test_policy_protocol() -> None:
    policy = _FakePolicy()
    assert isinstance(policy, Policy)

    allowed = policy.check("developer", ToolCall(id="c1", name="read", args={"path": "a.py"}))
    assert allowed == Decision(action="allow", reason="")

    denied = policy.check("developer", ToolCall(id="c2", name="run", args={"cmd": "rm"}))
    assert denied.action == "deny"
    assert "developer" in denied.reason
