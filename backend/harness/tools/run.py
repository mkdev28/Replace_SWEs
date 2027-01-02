from pydantic import BaseModel, Field

from backend.harness.context.trim import trim_output
from backend.schemas.sandbox import ExecResult, Sandbox
from backend.schemas.tool import ToolResult


class RunInput(BaseModel):
    """Input arguments for the run tool."""

    cmd: list[str] = Field(
        min_length=1,
        description=(
            "Command argv list to execute directly without a shell wrapper "
            '(e.g. ["pytest", "-q"] or ["python", "-m", "pytest", "-q"]). '
            "Do not wrap commands in bash -lc / sh -c."
        ),
    )
    timeout_s: int = Field(
        default=30,
        ge=1,
        le=300,
        description=(
            "Command timeout in SECONDS (NOT milliseconds). "
            "Valid integer range: 1 to 300; default: 30. "
            "Examples: 30, 60, 120. Omit timeout_s to use the 30-second default."
        ),
    )


def _format_exec_output(
    res: ExecResult,
    *,
    head_chars: int,
    tail_chars: int,
) -> str:
    parts: list[str] = []
    if res.stdout:
        parts.append(res.stdout.rstrip("\n"))
    if res.stderr:
        parts.append(f"[stderr]\n{res.stderr.rstrip('\n')}")
    combined = "\n".join(parts) if parts else "(no output)"
    trimmed = trim_output(combined, head_chars=head_chars, tail_chars=tail_chars)
    if res.timed_out:
        return f"Command timed out.\n{trimmed}"
    if res.exit_code != 0:
        return f"Exit code {res.exit_code}.\n{trimmed}"
    return trimmed


def _normalize_run_cmd(cmd: list[str]) -> list[str]:
    """Normalize pytest invocations to `python -m pytest` with `/tmp/.pytest_cache`.

    Runs after policy evaluation so command-policy enforcement is unchanged.
    """
    if not cmd:
        return cmd
    if cmd[0] == "pytest":
        prefix = ["python", "-m", "pytest"]
        rest = cmd[1:]
    elif len(cmd) >= 3 and cmd[0] in {"python", "python3"} and cmd[1] == "-m" and cmd[2] == "pytest":
        prefix = list(cmd[:3])
        rest = cmd[3:]
    else:
        return cmd

    if any("cache_dir=" in arg for arg in rest):
        return [*prefix, *rest]
    return [*prefix, "-o", "cache_dir=/tmp/.pytest_cache", *rest]


class RunTool:
    """Execute a command inside the configured Sandbox with bounded output."""

    name = "run"
    description = (
        "Run a command in the workspace sandbox with a timeout in SECONDS "
        "(integer 1-300, default 30; NEVER milliseconds). "
        'Omit timeout_s to use the default 30s, e.g. {"cmd": ["pytest", "-q"]} '
        'or {"cmd": ["pytest", "-q"], "timeout_s": 60}.'
    )
    input_model = RunInput

    def __init__(
        self,
        sandbox: Sandbox,
        *,
        head_chars: int = 2000,
        tail_chars: int = 2000,
    ) -> None:
        self._sandbox = sandbox
        self._head_chars = head_chars
        self._tail_chars = tail_chars

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        assert isinstance(args, RunInput)
        res = self._sandbox.exec(_normalize_run_cmd(args.cmd), args.timeout_s)
        ok = res.exit_code == 0 and not res.timed_out
        output = _format_exec_output(
            res,
            head_chars=self._head_chars,
            tail_chars=self._tail_chars,
        )
        return ToolResult(ok=ok, output=output)
