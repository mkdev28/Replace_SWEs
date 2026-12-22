from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.schemas.sandbox import CheckResult, ExecResult, Sandbox

EXAMPLES_DIR = Path(__file__).parent


class _FakeSandbox:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self, workspace: str, image: str) -> None:
        self.started = True

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        return ExecResult(exit_code=0, stdout=" ".join(cmd), stderr="")

    def stop(self) -> None:
        self.stopped = True


def test_exec_result_example_validates() -> None:
    raw = (EXAMPLES_DIR / "exec_result.json").read_text(encoding="utf-8")
    obj = ExecResult.model_validate_json(raw)
    assert obj.exit_code == 0
    assert obj.timed_out is False
    assert obj.duration_s == 0.14
    assert ExecResult.model_validate_json(obj.model_dump_json()) == obj


def test_check_result_example_validates() -> None:
    raw = (EXAMPLES_DIR / "check_result.json").read_text(encoding="utf-8")
    obj = CheckResult.model_validate_json(raw)
    assert obj.name == "pytest"
    assert obj.passed is True
    assert CheckResult.model_validate_json(obj.model_dump_json()) == obj


def test_sandbox_models_defaults_and_validation() -> None:
    minimal = ExecResult(exit_code=1, stdout="", stderr="boom")
    assert minimal.timed_out is False
    assert minimal.duration_s == 0.0

    with pytest.raises(ValidationError):
        ExecResult.model_validate({"exit_code": "bad", "stdout": "", "stderr": ""})
    with pytest.raises(ValidationError):
        CheckResult.model_validate({"name": "ruff", "passed": "not-a-bool", "output": ""})


def test_sandbox_protocol() -> None:
    sandbox = _FakeSandbox()
    assert isinstance(sandbox, Sandbox)
    sandbox.start("/tmp/ws", "harness-py312")
    res = sandbox.exec(["pytest", "-q"], timeout_s=30)
    sandbox.stop()
    assert sandbox.started is True
    assert sandbox.stopped is True
    assert res.exit_code == 0
    assert res.stdout == "pytest -q"
