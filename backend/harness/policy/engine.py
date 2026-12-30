import json
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.harness.tools.path_guard import resolve_workspace_path
from backend.schemas.model import ToolCall
from backend.schemas.policy import Decision

AuditFn = Callable[[str, ToolCall, Decision], None]

_PATH_TOOLS = frozenset({"read", "search", "docs_search", "write", "edit"})


class PolicyError(Exception):
    """Raised when a policy file cannot be loaded or fails validation."""


class PathToolRules(BaseModel):
    """Allow/ask/deny glob rules for path-scoped tools."""

    model_config = ConfigDict(extra="forbid")

    allow: list[str] = Field(default_factory=list)
    ask: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)


class RunToolRules(BaseModel):
    """Allow/ask/deny command prefix rules for the run tool."""

    model_config = ConfigDict(extra="forbid")

    allow_commands: list[str] = Field(default_factory=list)
    ask: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)


class FinishToolRules(BaseModel):
    """Rule for the finish tool."""

    model_config = ConfigDict(extra="forbid")

    allow: bool = False


class ToolRules(BaseModel):
    """Per-tool permission rules."""

    model_config = ConfigDict(extra="forbid")

    read: PathToolRules | None = None
    search: PathToolRules | None = None
    docs_search: PathToolRules | None = None
    write: PathToolRules | None = None
    edit: PathToolRules | None = None
    run: RunToolRules | None = None
    finish: FinishToolRules | None = None


class PolicyConfig(BaseModel):
    """Validated policy configuration for a single agent."""

    model_config = ConfigDict(extra="forbid")

    agent: str = Field(min_length=1)
    tools: ToolRules


def load_policy(path: str | Path) -> PolicyConfig:
    """Load and validate a YAML or JSON policy file into a PolicyConfig."""
    target = Path(path)
    if not target.exists():
        raise PolicyError(f"Policy file not found: {target}")
    raw = target.read_text(encoding="utf-8")
    if not raw.strip():
        raise PolicyError(f"Policy file is empty: {target}")

    data: Any
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PolicyError(f"Invalid policy syntax in {target}: {exc}") from exc
    else:
        try:
            data = yaml.safe_load(raw)
        except Exception as exc:
            raise PolicyError(f"Invalid policy YAML in {target}: {exc}") from exc

    if not isinstance(data, dict):
        raise PolicyError(f"Policy file must contain a mapping: {target}")

    try:
        return PolicyConfig.model_validate(data)
    except ValidationError as exc:
        raise PolicyError(f"Invalid policy schema in {target}: {exc}") from exc


@lru_cache(maxsize=256)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a workspace-relative POSIX glob pattern (supporting **) to regex."""
    norm = pattern.strip().lstrip("/")
    if norm.startswith("workspace/"):
        norm = norm[len("workspace/") :]
    elif norm == "workspace":
        norm = "**"

    if norm == "**":
        return re.compile(r"^.*$")

    parts: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        if norm.startswith("**/", i):
            parts.append("(?:.+/)?")
            i += 3
        elif norm.startswith("/**", i) and i + 3 == n:
            parts.append("(?:/.*)?")
            i += 3
        elif norm.startswith("**", i):
            parts.append(".*")
            i += 2
        elif norm[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif norm[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(norm[i]))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _matches_path(rel_posix: str, pattern: str) -> bool:
    """Return True if workspace-relative POSIX path matches the glob pattern."""
    regex = _compile_glob(pattern)
    if rel_posix == ".":
        norm = pattern.strip().lstrip("/")
        return norm in {"**", "workspace/**", "workspace", "."}
    return bool(regex.match(rel_posix))


def _matches_command(cmd: list[str], pattern: str) -> bool:
    """Return True if normalized argv list starts with the pattern's tokens."""
    pat_tokens = pattern.split()
    if not pat_tokens or len(cmd) < len(pat_tokens):
        return False
    exe = Path(cmd[0]).name
    if exe.lower().endswith(".exe"):
        exe = exe[:-4]
    norm_cmd = [exe, *cmd[1:]]
    return norm_cmd[: len(pat_tokens)] == pat_tokens


class PolicyEngine:
    """Evaluates tool calls against an agent's PolicyConfig (deny -> ask -> allow)."""

    def __init__(
        self,
        config: PolicyConfig,
        *,
        workspace: str | Path | None = None,
        audit_fn: AuditFn | None = None,
    ) -> None:
        self._config = config
        self._workspace = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
        self._audit_fn = audit_fn

    def _record(self, agent: str, call: ToolCall, decision: Decision) -> Decision:
        if self._audit_fn is not None:
            self._audit_fn(agent, call, decision)
        return decision

    def check(self, agent: str, call: ToolCall) -> Decision:
        """Return allow, ask, or deny for the proposed tool call."""
        if agent != self._config.agent:
            return self._record(
                agent,
                call,
                Decision(
                    action="deny",
                    reason=f"Policy is for agent '{self._config.agent}', not '{agent}'.",
                ),
            )

        if call.name in _PATH_TOOLS:
            decision = self._check_path_tool(call)
        elif call.name == "run":
            decision = self._check_run_tool(call)
        elif call.name == "finish":
            decision = self._check_finish_tool()
        else:
            decision = Decision(
                action="deny",
                reason=f"Tool '{call.name}' is not allowed by policy (default deny).",
            )
        return self._record(agent, call, decision)

    def _check_path_tool(self, call: ToolCall) -> Decision:
        rules: PathToolRules | None = getattr(self._config.tools, call.name, None)
        if rules is None:
            return Decision(
                action="deny",
                reason=f"No policy rules configured for tool '{call.name}' (default deny).",
            )

        raw_path = call.args.get("path")
        if raw_path is None and call.name in {"read", "search", "docs_search"}:
            raw_path = "."
        if not isinstance(raw_path, str) or not raw_path.strip():
            return Decision(
                action="deny",
                reason=f"Tool '{call.name}' requires a non-empty 'path' string.",
            )

        try:
            target = resolve_workspace_path(str(self._workspace), raw_path)
        except ValueError as exc:
            return Decision(action="deny", reason=str(exc))

        rel = target.relative_to(self._workspace).as_posix()

        for pattern in rules.deny:
            if _matches_path(rel, pattern):
                return Decision(
                    action="deny",
                    reason=f"Path '{rel}' is denied by rule '{pattern}' for '{call.name}'.",
                )
        for pattern in rules.ask:
            if _matches_path(rel, pattern):
                return Decision(
                    action="ask",
                    reason=f"Path '{rel}' requires approval by rule '{pattern}' for '{call.name}'.",
                )
        for pattern in rules.allow:
            if _matches_path(rel, pattern):
                return Decision(action="allow")

        return Decision(
            action="deny",
            reason=f"Path '{rel}' is not in allow rules for '{call.name}' (default deny).",
        )

    def _check_run_tool(self, call: ToolCall) -> Decision:
        rules = self._config.tools.run
        if rules is None:
            return Decision(
                action="deny",
                reason="No policy rules configured for tool 'run' (default deny).",
            )

        cmd = call.args.get("cmd")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(part, str) and part for part in cmd):
            return Decision(
                action="deny",
                reason="Tool 'run' requires a non-empty 'cmd' list of strings.",
            )

        for pattern in rules.deny:
            if _matches_command(cmd, pattern):
                return Decision(
                    action="deny",
                    reason=f"Command '{' '.join(cmd)}' is denied by rule '{pattern}'.",
                )
        for pattern in rules.ask:
            if _matches_command(cmd, pattern):
                return Decision(
                    action="ask",
                    reason=f"Command '{' '.join(cmd)}' requires approval by rule '{pattern}'.",
                )
        for pattern in rules.allow_commands:
            if _matches_command(cmd, pattern):
                return Decision(action="allow")

        return Decision(
            action="deny",
            reason=f"Command '{' '.join(cmd)}' is not in allow_commands (default deny).",
        )

    def _check_finish_tool(self) -> Decision:
        rules = self._config.tools.finish
        if rules is not None and rules.allow:
            return Decision(action="allow")
        return Decision(
            action="deny",
            reason="Tool 'finish' is not allowed by policy (default deny).",
        )
