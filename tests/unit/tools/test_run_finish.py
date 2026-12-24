import sys
from pathlib import Path

from pydantic import BaseModel

from backend.harness.sandbox.local import LocalSandbox
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.registry import ToolRegistry
from backend.harness.tools.run import RunInput, RunTool
from backend.schemas.model import ToolCall
from backend.schemas.sandbox import ExecResult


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

    finish_desc = FinishTool(output_model=CustomOutput).description
    assert "REQUIRED" in finish_desc
    assert "checks" in finish_desc.lower()
    assert "plain text" in finish_desc.lower()


class _RecordingSandbox:
    def __init__(self) -> None:
        self.timeouts: list[int] = []

    def start(self, workspace: str, image: str) -> None:
        return None

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        self.timeouts.append(timeout_s)
        return ExecResult(exit_code=0, stdout="ok", stderr="")

    def stop(self) -> None:
        return None


def test_run_timeout_schema_documents_seconds_and_limits() -> None:
    schema = RunInput.model_json_schema()
    timeout_schema = schema["properties"]["timeout_s"]
    desc = timeout_schema["description"]
    assert timeout_schema["default"] == 30
    assert timeout_schema["minimum"] == 1
    assert timeout_schema["maximum"] == 300
    assert "SECONDS" in desc
    assert "NOT milliseconds" in desc
    assert "1 to 300" in desc
    assert "30" in desc

    tool_desc = RunTool(_RecordingSandbox()).description
    assert "SECONDS" in tool_desc
    assert "1-300" in tool_desc
    assert "Omit timeout_s" in tool_desc


def test_run_timeout_valid_default_and_invalid_values(tmp_path: Path) -> None:
    sandbox = _RecordingSandbox()
    registry = ToolRegistry()
    registry.register(RunTool(sandbox))
    dispatcher = Dispatcher(registry)

    # Omitted timeout_s uses default 30; explicit boundary values 1, 30, 300 succeed
    for call_id, args, expected in [
        ("t_default", {"cmd": ["pytest", "-q"]}, 30),
        ("t_min", {"cmd": ["pytest", "-q"], "timeout_s": 1}, 1),
        ("t_mid", {"cmd": ["pytest", "-q"], "timeout_s": 30}, 30),
        ("t_max", {"cmd": ["pytest", "-q"], "timeout_s": 300}, 300),
        # Unknown param `timeout` is ignored by default Pydantic config; `timeout_s` stays 30
        ("t_wrong_key", {"cmd": ["pytest", "-q"], "timeout": 100000}, 30),
    ]:
        res = dispatcher.run(ToolCall(id=call_id, name="run", args=args), str(tmp_path))
        assert res.ok is True
        assert sandbox.timeouts[-1] == expected

    # Out-of-range values return clean validation failures (never crash or weaken max=300)
    for bad_timeout in (0, -5, 301, 100000):
        res = dispatcher.run(
            ToolCall(
                id=f"t_bad_{bad_timeout}",
                name="run",
                args={"cmd": ["pytest", "-q"], "timeout_s": bad_timeout},
            ),
            str(tmp_path),
        )
        assert res.ok is False
        assert "Invalid arguments for 'run'" in res.output
        assert "timeout_s" in res.output


def test_write_returns_error_when_parent_path_is_an_existing_file(tmp_path: Path) -> None:
    from backend.harness.tools.write import WriteInput, WriteTool

    (tmp_path / "pytest").write_text("file", encoding="utf-8")
    res = WriteTool().run(WriteInput(path="pytest/__init__.py", content=""), str(tmp_path))
    assert res.ok is False
    assert "regular file already exists" in res.output
