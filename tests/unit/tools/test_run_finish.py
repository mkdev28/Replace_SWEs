import sys
from pathlib import Path

from pydantic import BaseModel

from backend.harness.sandbox.local import LocalSandbox
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.registry import ToolRegistry
from backend.harness.tools.run import RunTool
from backend.schemas.model import ToolCall


class CustomOutput(BaseModel):
    summary: str
    passed: bool


def test_run_tool_truncates_long_output(tmp_path: Path) -> None:
    sandbox = LocalSandbox()
    sandbox.start(str(tmp_path), "local")
    try:
        registry = ToolRegistry()
        registry.register(RunTool(sandbox, head_chars=25, tail_chars=25))
        dispatcher = Dispatcher(registry)

        call = ToolCall(
            id="c1",
            name="run",
            args={"cmd": [sys.executable, "-c", "print('X' * 200)"]},
        )
        result = dispatcher.run(call, str(tmp_path))
        assert result.ok is True
        assert "[truncated" in result.output
        assert result.output.startswith("X" * 25)
    finally:
        sandbox.stop()


def test_run_tool_reports_timeout_as_failure(tmp_path: Path) -> None:
    sandbox = LocalSandbox()
    sandbox.start(str(tmp_path), "local")
    try:
        registry = ToolRegistry()
        registry.register(RunTool(sandbox))
        dispatcher = Dispatcher(registry)

        call = ToolCall(
            id="c2",
            name="run",
            args={
                "cmd": [sys.executable, "-c", "import time; time.sleep(5)"],
                "timeout_s": 1,
            },
        )
        result = dispatcher.run(call, str(tmp_path))
        assert result.ok is False
        assert "timed out" in result.output.lower()
    finally:
        sandbox.stop()


def test_finish_tool_uses_configured_output_model(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(FinishTool(output_model=CustomOutput))
    dispatcher = Dispatcher(registry)

    good = dispatcher.run(
        ToolCall(id="f1", name="finish", args={"summary": "fixed", "passed": True}),
        str(tmp_path),
    )
    assert good.ok is True
    assert '"summary":"fixed"' in good.output

    bad = dispatcher.run(
        ToolCall(id="f2", name="finish", args={"summary": "missing passed"}),
        str(tmp_path),
    )
    assert bad.ok is False
    assert "Invalid arguments for 'finish'" in bad.output
