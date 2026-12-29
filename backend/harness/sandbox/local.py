import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from backend.schemas.sandbox import ExecResult

IGNORE_DIRS = (".venv", "__pycache__", ".pytest_cache", ".ruff_cache")


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


class SandboxCrashedError(RuntimeError):
    """Raised when a sandbox work directory or container is missing or crashed."""


class LocalSandbox:
    """Executes commands in a temporary copy of the workspace with timeouts."""

    def __init__(self) -> None:
        self._temp_dir: Path | None = None
        self._work_dir: Path | None = None
        self._workspace: str | None = None
        self._image: str = "local"

    @property
    def work_dir(self) -> Path | None:
        return self._work_dir

    def start(self, workspace: str, image: str = "local") -> None:
        """Create an isolated temporary copy of `workspace`."""
        self.stop()
        src = Path(workspace).resolve()
        if not src.exists() or not src.is_dir():
            raise ValueError(f"Workspace does not exist or is not a directory: {src}")
        temp_root = Path(tempfile.mkdtemp(prefix="harness_sandbox_"))
        dest = temp_root / "workspace"
        shutil.copytree(
            src,
            dest,
            ignore=shutil.ignore_patterns(*IGNORE_DIRS),
            symlinks=True,
        )
        self._temp_dir = temp_root
        self._work_dir = dest
        self._workspace = workspace
        self._image = image

    def restart(self) -> None:
        """Restart the sandbox using the previously started workspace and image."""
        if self._workspace is None:
            raise RuntimeError("Sandbox was never started; cannot restart.")
        self.start(self._workspace, self._image)

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        """Run `cmd` inside the temporary workspace copy with `timeout_s`."""
        if self._work_dir is None:
            raise RuntimeError("Sandbox is not started; call start() first.")
        if not self._work_dir.exists():
            raise SandboxCrashedError(f"Sandbox work_dir missing: {self._work_dir}")
        if not cmd:
            raise ValueError("cmd must not be empty")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=self._work_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
            return ExecResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                duration_s=time.monotonic() - started,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                exit_code=-1,
                stdout=_coerce_text(exc.stdout),
                stderr=_coerce_text(exc.stderr),
                timed_out=True,
                duration_s=time.monotonic() - started,
            )

    def stop(self) -> None:
        """Remove the temporary workspace copy."""
        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        self._temp_dir = None
        self._work_dir = None
