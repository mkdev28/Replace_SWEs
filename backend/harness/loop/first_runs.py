import argparse
import json
import os
import re
import shlex
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from pydantic import BaseModel, Field

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.adapters.openai_compat import (
    AdapterError,
    OpenAICompatibleAdapter,
    Transport,
)
from backend.harness.checks.runner import CheckSpec, run_checks
from backend.harness.cli import CliFinishOutput, TaskInput
from backend.harness.config import _parse_config_file, load_agent_config
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.runner import run_agent
from backend.harness.sandbox.local import LocalSandbox
from backend.harness.tools import (
    Dispatcher,
    EditTool,
    ReadTool,
    SearchTool,
    ToolRegistry,
    WriteTool,
)
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.run import RunTool
from backend.harness.usage import CostMeter, format_cost, load_prices
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext, RunResult

FIRST_THREE_TASKS: tuple[str, ...] = (
    "fix-pagination-001",
    "fix-discount-002",
    "fix-cache-003",
)
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_API_KEY_ENV = "GROQ_API_KEY"
MAX_RETRY_AFTER_S = 60.0

RawHttpFn = Callable[
    [str, dict[str, str], dict[str, Any], float],
    tuple[int, dict[str, str], str],
]


class EvalTaskSpec(BaseModel):
    """Schema for an eval task definition under evals/tasks/."""

    id: str = Field(min_length=1)
    repo: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    checks: list[str] = Field(default_factory=list)
    hidden_checks: list[str] = Field(default_factory=list)
    limits: Limits | None = None


class FirstRunResult(BaseModel):
    """Outcome, log path, timing, and cost for a single eval task run."""

    task_id: str
    model_alias: str
    model_id: str
    run_id: str
    status: str
    visible_passed: bool
    hidden_passed: bool
    passed: bool
    total_tokens: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cost_inr: float
    duration_s: float
    log_path: str
    reason: str = ""
    last_model_message: str = ""


class ModelComparison(BaseModel):
    """Aggregated metrics for running all tasks on one configured model."""

    model_alias: str
    model_id: str
    results: list[FirstRunResult]
    solved_count: int
    total_count: int
    success_rate: float
    total_tokens: int
    total_cost_usd: float
    total_cost_inr: float
    total_duration_s: float


_SHELL_META = ("|", ";", "&&", "||", "<<", ">>", ">", "<", "`", "$(", "\n")


class _VenvLocalSandbox(LocalSandbox):
    """LocalSandbox that maps pytest/python/pip (and simple bash/sh wrappers) to active venv."""

    def exec(self, cmd: list[str], timeout_s: int):  # type: ignore[override]
        from backend.schemas.sandbox import ExecResult

        resolved = list(cmd)
        if (
            len(resolved) == 3
            and resolved[0] in ("bash", "sh")
            and resolved[1] in ("-c", "-lc")
        ):
            script = resolved[2]
            if any(tok in script for tok in _SHELL_META):
                return ExecResult(
                    exit_code=1,
                    stdout="",
                    stderr=(
                        "Shell wrappers with operators/heredocs are not supported here. "
                        'Pass command argv directly, e.g. ["pytest", "-q"].'
                    ),
                )
            try:
                parsed = shlex.split(script)
            except ValueError as exc:
                return ExecResult(
                    exit_code=1,
                    stdout="",
                    stderr=f"Invalid shell command string: {exc}",
                )
            if parsed:
                resolved = parsed

        if resolved:
            if resolved[0] == "pytest":
                resolved = [sys.executable, "-m", "pytest", *resolved[1:]]
            elif resolved[0] in ("python", "python3"):
                resolved = [sys.executable, *resolved[1:]]
            elif resolved[0] == "pip":
                resolved = [sys.executable, "-m", "pip", *resolved[1:]]
        try:
            return super().exec(resolved, timeout_s)
        except FileNotFoundError:
            return ExecResult(
                exit_code=127,
                stdout="",
                stderr=(
                    f"Command not found: '{resolved[0]}'. "
                    "Use `read`/`search` tools to inspect files, or run `pytest`/`python`."
                ),
            )


class _AllowAllPolicy:
    """Permissive P1 placeholder policy until M14 policy engine is wired."""

    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


_TOOL_VALIDATION_RE = re.compile(
    r"parameters for tool (?P<tool>[\w.-]+) did not match schema:\s*"
    r"(?:errors:\s*\[(?P<errors_bracket>.+?)\]|(?P<errors_plain>[^\"{}]+))",
    re.IGNORECASE,
)
_UNKNOWN_TOOL_RE = re.compile(
    r"attempted to call tool ['\"]?(?P<tool>[^'\"\s]+)['\"]?",
    re.IGNORECASE,
)


def _extract_tool_names(tools: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    for entry in tools or []:
        fn = entry.get("function") if isinstance(entry, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _format_tool_validation_feedback(
    msg: str,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Build targeted feedback from provider-side tool-schema validation errors."""
    unknown_match = _UNKNOWN_TOOL_RE.search(msg)
    if unknown_match:
        bad_tool = unknown_match.group("tool")
        available = _extract_tool_names(tools)
        available_note = (
            f" Available tools: {', '.join(available)}."
            if available
            else ""
        )
        return (
            f"Tool '{bad_tool}' is not available.{available_note} "
            "Respond with a valid structured tool call."
        )

    match = _TOOL_VALIDATION_RE.search(msg)
    if match:
        tool = match.group("tool")
        errors = (match.group("errors_bracket") or match.group("errors_plain") or "").strip()
        param_match = re.search(r"/([A-Za-z0-9_.-]+)", errors)
        param = param_match.group(1) if param_match else None
        target_desc = f"parameter '{param}'" if param else "arguments"
        unit_hint = (
            " `timeout_s` is measured in SECONDS (integer 1-300, default 30), "
            "NOT milliseconds. Omit `timeout_s` to use the default."
            if param == "timeout_s"
            else ""
        )
        return (
            f"Tool call validation failed for tool '{tool}' ({target_desc}): {errors}. "
            f"Retry '{tool}' with valid JSON arguments matching its schema.{unit_hint}"
        )
    return (
        f"Your previous tool call failed schema validation ({msg}). "
        "Retry with valid JSON arguments matching the tool schema."
    )


class _ToolValidationRepairAdapter:
    """Retries Groq HTTP 400 tool_use_failed / schema validation errors with feedback."""

    def __init__(self, inner: ModelAdapter, *, max_repairs: int = 1) -> None:
        self._inner = inner
        self._max_repairs = max_repairs

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        current_messages = list(messages)
        for attempt in range(self._max_repairs + 1):
            try:
                return self._inner.call(
                    current_messages,
                    tools,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except AdapterError as exc:
                msg = str(exc)
                is_tool_validation = (
                    "tool_use_failed" in msg or "Tool call validation failed" in msg
                )
                if not is_tool_validation or attempt >= self._max_repairs:
                    raise
                current_messages = [
                    *current_messages,
                    {
                        "role": "user",
                        "content": _format_tool_validation_feedback(msg, tools),
                    },
                ]
        raise AdapterError("Tool validation repair loop exited unexpectedly.")


class _CostTrackingAdapter:
    """Wraps a ModelAdapter to record per-call token and currency cost."""

    def __init__(self, inner: ModelAdapter, meter: CostMeter, model_id: str) -> None:
        self._inner = inner
        self._meter = meter
        self._model_id = model_id

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        reply = self._inner.call(
            messages,
            tools,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        breakdown = self._meter.record(reply.usage, self._model_id)
        if reply.usage.cost_usd == 0.0 and breakdown.cost_usd > 0.0:
            reply = reply.model_copy(
                update={
                    "usage": Usage(
                        input_tokens=reply.usage.input_tokens,
                        output_tokens=reply.usage.output_tokens,
                        cost_usd=breakdown.cost_usd,
                    )
                }
            )
        return reply


def _default_raw_http(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, dict[str, str], str]:
    data = json.dumps(payload).encode("utf-8")
    req_headers = dict(headers)
    if not any(k.lower() == "user-agent" for k in req_headers):
        req_headers["User-Agent"] = "M13-Harness/0.1"
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), resp_headers, body


def _parse_retry_after(
    header_value: str | None,
    *,
    default_s: float,
    max_wait_s: float = MAX_RETRY_AFTER_S,
) -> float:
    if header_value is None:
        return min(default_s, max_wait_s)
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return min(default_s, max_wait_s)
    if parsed < 0:
        return 0.0
    return min(parsed, max_wait_s)


def make_rate_limit_transport(
    *,
    max_429_retries: int = 3,
    base_delay_s: float = 1.0,
    max_wait_s: float = MAX_RETRY_AFTER_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    raw_http: RawHttpFn | None = None,
) -> Transport:
    """Build an OpenAICompatibleAdapter transport that respects Retry-After on HTTP 429."""
    http_fn = raw_http or _default_raw_http

    def _transport(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> tuple[int, str]:
        for attempt in range(max_429_retries + 1):
            status, resp_headers, body = http_fn(url, headers, payload, timeout_s)
            if status != 429:
                return status, body
            if attempt >= max_429_retries:
                raise AdapterError(
                    f"Groq rate limit (HTTP 429) persisted after {max_429_retries} retries."
                )
            normalized_headers = {k.lower(): v for k, v in resp_headers.items()}
            wait_s = _parse_retry_after(
                normalized_headers.get("retry-after"),
                default_s=base_delay_s * (2**attempt),
                max_wait_s=max_wait_s,
            )
            sleep_fn(wait_s)
        raise AdapterError("Rate-limit retry loop exited unexpectedly.")

    return _transport


def resolve_api_key(api_key_env: str = DEFAULT_API_KEY_ENV) -> str:
    """Read the provider API key from environment without exposing its value."""
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Environment variable '{api_key_env}' is not set. "
            f"Set {api_key_env} locally before running against a real model."
        )
    return api_key


def load_eval_task(task_id: str, evals_root: Path = Path("evals")) -> EvalTaskSpec:
    """Load and validate an eval task spec from evals/tasks/<task_id>.yaml."""
    task_path = evals_root / "tasks" / f"{task_id}.yaml"
    data = _parse_config_file(task_path)
    return EvalTaskSpec.model_validate(data)


def _to_check_specs(commands: Sequence[str]) -> list[CheckSpec]:
    specs: list[CheckSpec] = []
    for raw_cmd in commands:
        parts = shlex.split(raw_cmd)
        if not parts:
            continue
        if parts[0] == "pytest":
            parts = [sys.executable, "-m", "pytest", *parts[1:]]
        specs.append(CheckSpec(name=raw_cmd, cmd=parts))
    return specs


def _build_eval_registry(sandbox: LocalSandbox) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(WriteTool())
    registry.register(EditTool())
    registry.register(SearchTool())
    registry.register(RunTool(sandbox))
    registry.register(FinishTool(output_model=CliFinishOutput))
    return registry


def _verify_hidden_tests(
    *,
    task: EvalTaskSpec,
    modified_workspace: Path,
    evals_root: Path,
) -> bool:
    """Copy final modified workspace into a fresh sandbox, mount hidden tests, and run them."""
    hidden_src = (evals_root / "hidden" / task.id).resolve()
    if not hidden_src.is_dir():
        return False

    verify_sandbox = _VenvLocalSandbox()
    try:
        verify_sandbox.start(str(modified_workspace))
        if verify_sandbox.work_dir is None:
            return False
        shutil.copytree(hidden_src, verify_sandbox.work_dir / "tests_hidden")
        hidden_specs = _to_check_specs(task.hidden_checks or ["pytest -q tests_hidden"])
        results = run_checks(hidden_specs, verify_sandbox)
        return bool(results) and all(r.passed for r in results)
    finally:
        verify_sandbox.stop()


def _build_fake_task_adapter(task_id: str) -> FakeModelAdapter:
    """Deterministic offline script for smoke-testing each of the first three tasks."""
    edits: dict[str, tuple[str, str, str]] = {
        "fix-pagination-001": (
            "src/pagination.py",
            "start + page_size - 1",
            "start + page_size",
        ),
        "fix-discount-002": (
            "src/pricing.py",
            "round(price - (percent / 100), 2)",
            "round(price * (1 - percent / 100), 2)",
        ),
        "fix-cache-003": (
            "src/cache.py",
            "if now > expires_at:",
            "if now >= expires_at:",
        ),
    }
    if task_id not in edits:
        raise ValueError(f"No built-in fake script for task '{task_id}'")
    path, old_text, new_text = edits[task_id]
    return FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read", args={"path": path})],
                usage=Usage(input_tokens=60, output_tokens=20),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="edit",
                        args={"path": path, "old_text": old_text, "new_text": new_text},
                    )
                ],
                usage=Usage(input_tokens=80, output_tokens=30),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(id="c3", name="run", args={"cmd": ["pytest", "-q"]})
                ],
                usage=Usage(input_tokens=90, output_tokens=20),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c4",
                        name="finish",
                        args={"summary": f"Fixed {task_id} and verified pytest passes."},
                    )
                ],
                usage=Usage(input_tokens=100, output_tokens=25),
                stop_reason="tool_calls",
            ),
        ]
    )


def run_eval_task(
    task_id: str,
    *,
    model_alias: str = "cheap-coder",
    adapter: ModelAdapter | None = None,
    use_fake: bool = False,
    agent_config_path: Path = Path("configs/agents/developer.yaml"),
    models_path: Path = Path("configs/models.yaml"),
    prices_path: Path = Path("configs/prices.yaml"),
    evals_root: Path = Path("evals"),
    log_dir: Path = Path(".harness_logs"),
    base_url: str = DEFAULT_GROQ_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    max_429_retries: int = 3,
    run_id: str | None = None,
) -> FirstRunResult:
    """Run one eval task end-to-end and verify hidden tests in a separate sandbox."""
    started = time.monotonic()
    resolved_run_id = run_id or f"run_{task_id}_{uuid.uuid4().hex[:8]}"
    task = load_eval_task(task_id, evals_root=evals_root)

    loaded = load_agent_config(agent_config_path, models_path=models_path)
    models_cfg_data = _parse_config_file(models_path)
    models_map = models_cfg_data.get("models", {})
    if model_alias not in models_map:
        raise ValueError(f"Unknown model alias '{model_alias}' in {models_path}")
    model_id = str(models_map[model_alias]["model_id"])

    prices = load_prices(prices_path)
    meter = CostMeter(prices)

    if adapter is not None:
        raw_adapter: ModelAdapter = adapter
    elif use_fake:
        raw_adapter = _build_fake_task_adapter(task_id)
    else:
        api_key = resolve_api_key(api_key_env)
        transport = make_rate_limit_transport(max_429_retries=max_429_retries)
        raw_adapter = _ToolValidationRepairAdapter(
            OpenAICompatibleAdapter(
                base_url=base_url,
                api_key=api_key,
                max_retries=0,
                transport=transport,
            )
        )

    tracked_adapter = _CostTrackingAdapter(raw_adapter, meter, model_id)
    check_commands = task.checks or loaded.config.checks
    check_specs = _to_check_specs(check_commands)
    effective_limits = task.limits or loaded.config.limits

    effective_config = AgentConfig(
        name=loaded.config.name,
        model=model_id,
        escalate_to=loaded.config.escalate_to,
        prompt=loaded.config.prompt,
        tools=loaded.config.tools,
        permissions=loaded.config.permissions,
        limits=effective_limits,
        checks=check_commands,
        output_model="CliFinishOutput",
    )

    log_path = log_dir / f"{resolved_run_id}.jsonl"
    logger = JsonlEventLogger(log_path, run_id=resolved_run_id, project_id="first-runs")
    logger.emit(
        EventKind.SESSION_STARTED,
        {"task_id": task.id, "model_alias": model_alias, "model_id": model_id},
        step=0,
    )

    agent_sandbox = _VenvLocalSandbox()
    visible_passed = False
    hidden_passed = False
    run_result: RunResult

    try:
        agent_sandbox.start(str(Path(task.repo).resolve()))
        if agent_sandbox.work_dir is None:
            raise RuntimeError("Failed to start LocalSandbox workspace.")
        workspace_str = str(agent_sandbox.work_dir)
        registry = _build_eval_registry(agent_sandbox)
        ctx = RunContext(
            model=tracked_adapter,
            tools=Dispatcher(registry),
            policy=_AllowAllPolicy(),
            sandbox=agent_sandbox,
            events=logger,
        )
        inputs = TaskInput(task_id=task.id, instruction=task.instruction)
        run_result = run_agent(
            effective_config,
            inputs,
            ctx,
            workspace=workspace_str,
            check_runner=lambda _cmds, sb: (
                run_checks(check_specs, sb) if sb is not None else []
            ),
            output_models={"CliFinishOutput": CliFinishOutput},
            max_tokens=int(models_map[model_alias].get("max_tokens", 8192)),
            run_id=resolved_run_id,
        )

        if run_result.status == "done":
            visible_passed = True
            hidden_passed = _verify_hidden_tests(
                task=task,
                modified_workspace=agent_sandbox.work_dir,
                evals_root=evals_root,
            )
    finally:
        agent_sandbox.stop()

    end_kind = EventKind.DONE if (run_result.status == "done" and hidden_passed) else EventKind.ERROR
    logger.emit(
        end_kind,
        {
            "task_id": task.id,
            "status": run_result.status,
            "visible_passed": visible_passed,
            "hidden_passed": hidden_passed,
            "total_tokens": meter.total_tokens,
            "cost_usd": meter.total_cost_usd,
            "cost_inr": meter.total_cost_inr,
            "changed_files": run_result.changed_files,
            "reason": run_result.reason,
        },
    )

    passed = run_result.status == "done" and visible_passed and hidden_passed
    last_model_message = ""
    for event in reversed(read_events(log_path)):
        if event.kind == EventKind.MODEL_CALL and event.data.get("text"):
            last_model_message = str(event.data["text"])
            break

    return FirstRunResult(
        task_id=task.id,
        model_alias=model_alias,
        model_id=model_id,
        run_id=resolved_run_id,
        status=run_result.status,
        visible_passed=visible_passed,
        hidden_passed=hidden_passed,
        passed=passed,
        total_tokens=meter.total_tokens,
        input_tokens=meter.total_input_tokens,
        output_tokens=meter.total_output_tokens,
        cost_usd=meter.total_cost_usd,
        cost_inr=meter.total_cost_inr,
        duration_s=time.monotonic() - started,
        log_path=str(log_path),
        reason=run_result.reason,
        last_model_message=last_model_message,
    )


def run_first_three(
    *,
    model_alias: str = "cheap-coder",
    adapter_factory: Callable[[str], ModelAdapter] | None = None,
    use_fake: bool = False,
    log_dir: Path = Path(".harness_logs"),
    base_url: str = DEFAULT_GROQ_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    max_429_retries: int = 3,
) -> ModelComparison:
    """Run tasks 1 to 3 sequentially on one model and aggregate metrics."""
    results: list[FirstRunResult] = []
    for task_id in FIRST_THREE_TASKS:
        injected = adapter_factory(task_id) if adapter_factory is not None else None
        res = run_eval_task(
            task_id,
            model_alias=model_alias,
            adapter=injected,
            use_fake=use_fake,
            log_dir=log_dir,
            base_url=base_url,
            api_key_env=api_key_env,
            max_429_retries=max_429_retries,
        )
        results.append(res)

    solved = sum(1 for r in results if r.passed)
    total = len(results)
    model_id = results[0].model_id if results else model_alias
    return ModelComparison(
        model_alias=model_alias,
        model_id=model_id,
        results=results,
        solved_count=solved,
        total_count=total,
        success_rate=(solved / total) if total else 0.0,
        total_tokens=sum(r.total_tokens for r in results),
        total_cost_usd=sum(r.cost_usd for r in results),
        total_cost_inr=sum(r.cost_inr for r in results),
        total_duration_s=sum(r.duration_s for r in results),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.harness.loop.first_runs",
        description="Run P1 eval tasks 1-3 sequentially and report pass/fail, cost, and logs.",
    )
    parser.add_argument(
        "--task",
        default="all",
        help="Task ID to run (fix-pagination-001, fix-discount-002, fix-cache-003) or 'all'.",
    )
    parser.add_argument(
        "--model",
        default="cheap-coder",
        help="Model alias from configs/models.yaml (cheap-coder, strong-planner, or 'both').",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use deterministic offline FakeModelAdapter instead of Groq.",
    )
    parser.add_argument("--log-dir", default=".harness_logs", help="Directory for JSONL logs.")
    parser.add_argument("--base-url", default=DEFAULT_GROQ_BASE_URL, help="OpenAI-compatible URL.")
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV, help="API key env var.")
    parser.add_argument("--max-429-retries", type=int, default=3, help="Max 429 retries.")
    return parser


def main(argv: list[str] | None = None, *, stdout: TextIO | None = None) -> int:
    out = stdout or sys.stdout
    args = _build_parser().parse_args(argv)
    aliases = ("cheap-coder", "strong-planner") if args.model == "both" else (args.model,)
    task_ids = FIRST_THREE_TASKS if args.task == "all" else (args.task,)
    log_dir = Path(args.log_dir)

    all_passed = True
    for alias in aliases:
        results: list[FirstRunResult] = []
        for task_id in task_ids:
            res = run_eval_task(
                task_id,
                model_alias=alias,
                use_fake=args.fake,
                log_dir=log_dir,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                max_429_retries=args.max_429_retries,
            )
            results.append(res)
            cost_str = format_cost(res.cost_usd, res.cost_inr)
            print(
                f"[{alias} ({res.model_id})] {res.task_id}: "
                f"passed={res.passed} (visible={res.visible_passed}, hidden={res.hidden_passed}) "
                f"tokens={res.total_tokens} cost={cost_str} "
                f"time={res.duration_s:.2f}s log={res.log_path}",
                file=out,
            )
            if not res.passed:
                all_passed = False
                if res.reason:
                    print(f"  reason: {res.reason}", file=out)
                if res.last_model_message:
                    print(f"  model_message: {res.last_model_message}", file=out)

        solved = sum(1 for r in results if r.passed)
        total_cost = format_cost(
            sum(r.cost_usd for r in results),
            sum(r.cost_inr for r in results),
        )
        print(
            f"Summary [{alias}]: solved={solved}/{len(results)} "
            f"tokens={sum(r.total_tokens for r in results)} "
            f"cost={total_cost} time={sum(r.duration_s for r in results):.2f}s",
            file=out,
        )

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
