import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from backend.harness.sandbox.local import SandboxCrashedError
from backend.schemas.sandbox import ExecResult

DEFAULT_SANDBOX_IMAGE = "harness-sandbox:check"


def resolve_sandbox_image(explicit: str | None = None) -> str:
    """Return configured Docker sandbox image, defaulting to DEFAULT_SANDBOX_IMAGE."""
    if explicit and explicit.strip():
        return explicit.strip()
    env_img = os.environ.get("HARNESS_SANDBOX_IMAGE", "").strip()
    return env_img or DEFAULT_SANDBOX_IMAGE

_CONTAINER_CRASH_RE = re.compile(
    r"(no such container|is not running|cannot exec in a stopped state|container .* not found)",
    re.IGNORECASE,
)

CommandRunner = Callable[[list[str], int], ExecResult]

DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
    "tests/protected",
    ".github",
    "policies",
    ".env",
)


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _default_runner(cmd: list[str], timeout_s: int) -> ExecResult:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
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


@dataclass(frozen=True)
class DockerSandboxConfig:
    """Hardening and resource settings for DockerSandbox (H5.5)."""

    user: str = "10001:10001"
    network_mode: str = "none"
    cpus: str = "1.0"
    memory: str = "512m"
    pids_limit: int = 64
    tmpfs_size: str = "128m"
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS
    start_timeout_s: int = 30
    container_name: str | None = None


def remove_container(
    name_or_id: str,
    *,
    runner: CommandRunner | None = None,
    timeout_s: int = 30,
) -> None:
    """Force-remove a Docker container by name or ID, ignoring missing containers."""
    target = name_or_id.strip()
    if not target:
        return
    run_fn = runner or _default_runner
    run_fn(["docker", "rm", "-f", target], timeout_s)


def make_tree_writable_for_container(root: Path) -> None:
    """Ensure copied/worktree files are writable by uid 10001 inside Docker."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        try:
            dp.chmod(dp.stat().st_mode | 0o777)
        except OSError:
            pass
        for name in filenames:
            fp = dp / name
            if fp.is_symlink():
                continue
            try:
                fp.chmod(fp.stat().st_mode | 0o666)
            except OSError:
                pass


class DockerSandbox:
    """Hardened Docker-backed Sandbox implementation (H5.5, known-gap #3)."""

    def __init__(
        self,
        config: DockerSandboxConfig | None = None,
        *,
        runner: CommandRunner | None = None,
    ) -> None:
        self._config = config or DockerSandboxConfig()
        self._runner = runner or _default_runner
        self._container_id: str | None = None

    @property
    def container_id(self) -> str | None:
        return self._container_id

    @property
    def container_name(self) -> str | None:
        return self._config.container_name

    def probe_writable(self, timeout_s: int = 10) -> None:
        """Verify uid 10001 can create and delete a file in /workspace."""
        res = self.exec(
            ["sh", "-c", "touch /workspace/.harness_write_probe && rm -f /workspace/.harness_write_probe"],
            timeout_s,
        )
        if res.timed_out or res.exit_code != 0:
            detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.exit_code}"
            raise RuntimeError(
                f"Docker workspace is not writable by uid {self._config.user}: {detail}"
            )

    def build_run_command(self, workspace: str, image: str) -> list[str]:
        """Build the hardened `docker run -d` command for `workspace` and `image`."""
        ws_root = Path(workspace).resolve()
        if not ws_root.exists() or not ws_root.is_dir():
            raise ValueError(f"Workspace does not exist or is not a directory: {ws_root}")

        cfg = self._config
        cmd = [
            "docker",
            "run",
            "-d",
        ]
        if cfg.container_name:
            cmd.extend(["--name", cfg.container_name])
        cmd.extend(
            [
                "--read-only",
                "--tmpfs",
                f"/tmp:rw,noexec,nosuid,size={cfg.tmpfs_size}",
                "--user",
                cfg.user,
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true",
                f"--network={cfg.network_mode}",
                f"--cpus={cfg.cpus}",
                f"--memory={cfg.memory}",
                f"--pids-limit={cfg.pids_limit}",
                "-w",
                "/workspace",
                "-v",
                f"{ws_root}:/workspace:rw",
            ]
        )

        for rel in cfg.protected_paths:
            rel_path = Path(rel)
            if rel_path.is_absolute():
                raise ValueError(f"Protected path must be relative: {rel}")
            target = (ws_root / rel_path).resolve()
            if not target.is_relative_to(ws_root):
                raise ValueError(f"Protected path escapes workspace: {rel}")
            if target.exists():
                container_path = f"/workspace/{rel_path.as_posix()}"
                cmd.extend(["-v", f"{target}:{container_path}:ro"])

        cmd.extend([image, "sleep", "infinity"])
        return cmd

    def start(self, workspace: str, image: str) -> None:
        """Start the hardened Docker container for `workspace`."""
        self.stop()
        run_cmd = self.build_run_command(workspace, image)
        res = self._runner(run_cmd, self._config.start_timeout_s)
        if res.exit_code != 0 or res.timed_out or not res.stdout.strip():
            detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.exit_code}"
            raise RuntimeError(f"Failed to start Docker sandbox: {detail}")
        self._container_id = res.stdout.strip()
        self._workspace = workspace
        self._image = image

    def restart(self) -> None:
        """Restart the Docker container using the previously started workspace and image."""
        if getattr(self, "_workspace", None) is None or getattr(self, "_image", None) is None:
            raise RuntimeError("DockerSandbox was never started; cannot restart.")
        self.start(self._workspace, self._image)  # type: ignore[arg-type]

    def _container_is_running(self) -> bool:
        if self._container_id is None:
            return False
        probe = self._runner(
            ["docker", "inspect", "-f", "{{.State.Running}}", self._container_id],
            self._config.start_timeout_s,
        )
        return (
            not probe.timed_out
            and probe.exit_code == 0
            and probe.stdout.strip().lower() == "true"
        )

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        """Execute `cmd` inside the running Docker container."""
        if self._container_id is None:
            raise RuntimeError("DockerSandbox is not started; call start() first.")
        if not cmd:
            raise ValueError("cmd must not be empty")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

        exec_cmd = ["docker", "exec", "-w", "/workspace", self._container_id, *cmd]
        res = self._runner(exec_cmd, timeout_s)
        if not res.timed_out and res.exit_code != 0:
            if res.exit_code == 125 or _CONTAINER_CRASH_RE.search(res.stderr or ""):
                raise SandboxCrashedError(
                    f"Docker sandbox crashed or container stopped: {res.stderr.strip() or res.exit_code}"
                )
            if res.exit_code in {126, 137} and not self._container_is_running():
                raise SandboxCrashedError(
                    f"Docker sandbox crashed or container stopped: {res.stderr.strip() or res.exit_code}"
                )
        return res

    def stop(self) -> None:
        """Force-remove the running Docker container if started."""
        if self._container_id is not None:
            cid = self._container_id
            self._container_id = None
            self._runner(["docker", "rm", "-f", cid], self._config.start_timeout_s)
