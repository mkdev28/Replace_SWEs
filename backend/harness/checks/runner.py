from pydantic import BaseModel, Field

from backend.harness.context.trim import trim_output
from backend.schemas.sandbox import CheckResult, ExecResult, Sandbox


class CheckSpec(BaseModel):
    """Definition of a single verification check to run in a sandbox."""

    name: str = Field(min_length=1)
    cmd: list[str] = Field(min_length=1)
    timeout_s: int = Field(default=60, ge=1, le=600)
    isolated_pytest: bool = False


def _prepare_cmd(spec: CheckSpec) -> list[str]:
    cmd = list(spec.cmd)
    if spec.isolated_pytest and "--noconftest" not in cmd:
        cmd.append("--noconftest")
    return cmd


def _format_check_output(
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
        return f"Check timed out.\n{trimmed}"
    return trimmed


def run_checks(
    checks: list[CheckSpec],
    sandbox: Sandbox,
    *,
    head_chars: int = 2000,
    tail_chars: int = 2000,
) -> list[CheckResult]:
    """Run all configured checks in `sandbox` and return CheckResult per check."""
    results: list[CheckResult] = []
    for spec in checks:
        cmd = _prepare_cmd(spec)
        res = sandbox.exec(cmd, spec.timeout_s)
        passed = res.exit_code == 0 and not res.timed_out
        output = _format_check_output(
            res,
            head_chars=head_chars,
            tail_chars=tail_chars,
        )
        results.append(CheckResult(name=spec.name, passed=passed, output=output))
    return results
