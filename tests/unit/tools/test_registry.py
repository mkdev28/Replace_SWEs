from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.path_guard import resolve_workspace_path
from backend.harness.tools.registry import ToolRegistry
from backend.schemas.model import ToolCall
from backend.schemas.tool import Tool, ToolResult


class _EchoInput(BaseModel):
    msg: str


class _EchoTool:
    name = "echo"
    description = "Echo a message back."
    input_model = _EchoInput

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, _EchoInput)
        return ToolResult(ok=True, output=f"{args.msg}@{Path(workspace).name}")


def test_register_and_dispatch_new_tool_without_changing_dispatcher(tmp_path: Path) -> None:
    reg = ToolRegistry()
    tool = _EchoTool()
    assert isinstance(tool, Tool)
    reg.register(tool)

    schemas = reg.openai_schemas()
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "echo"
    assert "msg" in schemas[0]["function"]["parameters"]["properties"]

    dispatcher = Dispatcher(reg)
    result = dispatcher.run(
        ToolCall(id="1", name="echo", args={"msg": "hello"}),
        str(tmp_path),
    )
    assert result.ok is True
    assert result.output == f"hello@{tmp_path.name}"


def test_dispatcher_reports_unknown_tool_and_invalid_args(tmp_path: Path) -> None:
    reg = ToolRegistry()
    reg.register(_EchoTool())
    dispatcher = Dispatcher(reg)

    unknown = dispatcher.run(ToolCall(id="1", name="nope", args={}), str(tmp_path))
    assert unknown.ok is False
    assert "echo" in unknown.output

    bad_args = dispatcher.run(ToolCall(id="2", name="echo", args={}), str(tmp_path))
    assert bad_args.ok is False
    assert "Invalid arguments" in bad_args.output


def test_resolve_workspace_path_refuses_traversal_and_outside_absolute(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("topsecret", encoding="utf-8")

    inside = ws / "ok.txt"
    inside.write_text("fine", encoding="utf-8")

    assert resolve_workspace_path(str(ws), "ok.txt") == inside.resolve()

    with pytest.raises(ValueError, match="outside the workspace"):
        resolve_workspace_path(str(ws), "../secret.txt")

    with pytest.raises(ValueError, match="outside the workspace"):
        resolve_workspace_path(str(ws), str(outside))
