from pydantic import BaseModel

from backend.schemas.config import AgentConfig, Limits
from backend.schemas.model import ToolCall
from backend.schemas.policy import Decision
from backend.schemas.sandbox import ExecResult
from backend.schemas.tool import ToolResult


class TaskInput(BaseModel):
    """Simple task input model for loop unit tests."""

    task_id: str = "task_001"
    prompt: str = "Fix the bug"


class FakeToolArgs(BaseModel):
    """Generic args for fake tools in loop tests."""

    value: str = ""


class FakeTool:
    """In-test Tool implementation recording calls and returning scripted/fixed output."""

    def __init__(
        self,
        name: str = "fake_tool",
        *,
        ok: bool = True,
        output: str = "ok",
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.description = f"Fake {name}"
        self.input_model = FakeToolArgs
        self._ok = ok
        self._output = output
        self._error = error
        self.invocations: list[tuple[BaseModel, str]] = []

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        self.invocations.append((args, workspace))
        if self._error is not None:
            raise self._error
        return ToolResult(ok=self._ok, output=self._output)


class FakePolicy:
    """In-test Policy mapping tool names to allow/ask/deny decisions."""

    def __init__(self, decisions: dict[str, Decision] | None = None) -> None:
        self._decisions = decisions or {}
        self.checked: list[tuple[str, ToolCall]] = []

    def check(self, agent: str, call: ToolCall) -> Decision:
        self.checked.append((agent, call))
        return self._decisions.get(call.name, Decision(action="allow"))


class FakeSandbox:
    """In-test Sandbox stub."""

    def start(self, workspace: str, image: str) -> None:
        return None

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        return ExecResult(exit_code=0, stdout="ok", stderr="")

    def stop(self) -> None:
        return None


def make_config(
    *,
    limits: Limits | None = None,
    checks: list[str] | None = None,
    tools: list[str] | None = None,
) -> AgentConfig:
    """Create a valid AgentConfig for loop unit tests."""
    return AgentConfig(
        name="developer",
        model="cheap-coder",
        prompt="prompts/developer.md",
        tools=tools or ["fake_tool", "finish"],
        permissions="policies/developer.yaml",
        limits=limits or Limits(),
        checks=checks or [],
        output_model="TaskOutput",
    )
