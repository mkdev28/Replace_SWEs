import ast
import os
import re
import shutil
from pathlib import Path

from pydantic import BaseModel, Field

from backend.harness.context.trim import trim_output
from backend.schemas.sandbox import CheckResult, ExecResult, Sandbox

_SUMMARY_ITEM_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|deselected)\b")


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


def count_hidden_tests(hidden_dir: Path) -> int:
    """Count `test_*` functions in `hidden_dir/test_*.py` via AST."""
    total = 0
    for test_file in sorted(hidden_dir.glob("test_*.py")):
        tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test_"
            ):
                total += 1
    return total


def pytest_summary_passed_exact(output: str, expected_count: int) -> bool:
    """Return True iff pytest summary reports `passed == expected_count` and zero fail/error/skip."""
    if expected_count <= 0:
        return False
    for line in reversed(output.splitlines()):
        matches = {
            kind: int(num) for num, kind in _SUMMARY_ITEM_RE.findall(line)
        }
        if not matches:
            continue
        passed = matches.get("passed", 0)
        failed = matches.get("failed", 0)
        errors = matches.get("error", 0) + matches.get("errors", 0)
        skipped = matches.get("skipped", 0)
        deselected = matches.get("deselected", 0)
        return (
            passed == expected_count
            and failed == 0
            and errors == 0
            and skipped == 0
            and deselected == 0
        )
    return False


def copy_src_only_for_hidden(modified_workspace: Path, dest_workspace: Path) -> None:
    """Copy only `src/` from `modified_workspace` into `dest_workspace`, rejecting escapes."""
    ws_root = modified_workspace.resolve()
    src_dir = ws_root / "src"
    if not src_dir.is_dir():
        return
    dest_src = dest_workspace / "src"
    dest_src.mkdir(parents=True, exist_ok=True)
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    for dirpath, dirnames, filenames in os.walk(src_dir, followlinks=False):
        cur = Path(dirpath).resolve()
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        rel_dir = cur.relative_to(src_dir)
        out_dir = dest_src / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in sorted(filenames):
            fp = cur / name
            if fp.is_symlink():
                resolved = fp.resolve(strict=True)
                if not resolved.is_relative_to(ws_root) or not resolved.is_file():
                    raise ValueError(f"Symlink escapes workspace: {fp}")
                shutil.copy2(resolved, out_dir / name)
            else:
                shutil.copy2(fp, out_dir / name)


def build_isolated_hidden_command() -> list[str]:
    """Return isolated pytest command that preserves PYTHONPATH and ignores agent configs."""
    return [
        "env",
        "PYTHONPATH=/workspace",
        "python",
        "-s",
        "-P",
        "-m",
        "pytest",
        "-q",
        "-c",
        "/dev/null",
        "--noconftest",
        "-o",
        "addopts=",
        "-o",
        "cache_dir=/tmp/.pytest_cache",
        "--rootdir=/workspace",
        "tests_hidden",
    ]
