from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from backend.schemas.tool import Tool, ToolResult

EXAMPLES_DIR = Path(__file__).parent


class _EchoInput(BaseModel):
    message: str


class _FakeTool:
    name = "echo"
    description = "Echoes a message."
    input_model = _EchoInput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        return ToolResult(ok=True, output=f"{workspace}: {args}")


def test_tool_result_example_validates() -> None:
    raw = (EXAMPLES_DIR / "tool_result.json").read_text(encoding="utf-8")
    obj = ToolResult.model_validate_json(raw)
    assert obj.ok is True
    assert obj.output == "Read 42 lines from src/app.py"
    round_trip = ToolResult.model_validate_json(obj.model_dump_json())
    assert round_trip == obj


def test_tool_result_rejects_missing_or_invalid_fields() -> None:
    with pytest.raises(ValidationError):
        ToolResult.model_validate({"ok": True})
    with pytest.raises(ValidationError):
        ToolResult.model_validate({"ok": "not-a-bool", "output": "hi"})


def test_tool_protocol() -> None:
    tool = _FakeTool()
    assert isinstance(tool, Tool)
    result = tool.run(_EchoInput(message="hello"), "/tmp/ws")
    assert result.ok is True
    assert "/tmp/ws" in result.output
