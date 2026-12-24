import argparse
import json
import logging
import os
import shlex
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TextIO

from pydantic import BaseModel, Field

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.adapters.openai_compat import (
    AdapterError,
    DailyQuotaExceededError,
    OpenAICompatibleAdapter,
    RateLimitError,
    Transport,
    extract_provider_error_detail,
    is_daily_quota_error,
    parse_retry_after,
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

logger = logging.getLogger(__name__)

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
    run_status: Literal["done", "blocked", "failed"] = "failed"
    code_correct: bool | Literal["unknown"] = "unknown"
    visible_passed: bool
    hidden_passed: bool
    passed: bool
    completed_by: Literal["finish", "text_fallback", "none"] = "none"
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
    tasks_not_run: list[str] = Field(default_factory=list)
    stopped_reason: str = ""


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
    now: float | None = None,
) -> float:
    return parse_retry_after(
        header_value,
        default_s=default_s,
        max_wait_s=max_wait_s,
        now=now,
    )


def make_rate_limit_transport(
    *,
    max_429_retries: int = 3,
    base_delay_s: float = 1.0,
    max_wait_s: float = MAX_RETRY_AFTER_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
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
            detail = extract_provider_error_detail(body)
            if is_daily_quota_error(body):
                logger.warning(
                    "Daily quota exhausted (HTTP 429) on attempt %d: %s",
                    attempt + 1,
                    detail,
                )
                raise DailyQuotaExceededError(
                    f"Provider daily quota exhausted (HTTP 429): {detail}",
                    attempts=attempt + 1,
                    detail=detail,
                )
            if attempt >= max_429_retries:
                logger.warning(
                    "Rate limit (HTTP 429) persisted after %d retries: %s",
                    max_429_retries,
                    detail,
                )
                raise RateLimitError(
                    f"Rate limit (HTTP 429) persisted after {max_429_retries} retries: {detail}",
                    attempts=max_429_retries + 1,
                    detail=detail,
                )
            normalized_headers = {k.lower(): v for k, v in resp_headers.items()}
            raw_retry_after = normalized_headers.get("retry-after")
            wait_s = _parse_retry_after(
                raw_retry_after,
                default_s=base_delay_s * (2**attempt),
                max_wait_s=max_wait_s,
                now=now_fn(),
            )
            logger.warning(
                "HTTP 429 rate limited (attempt %d/%d, retry_after=%r, wait=%.2fs): %s",
                attempt + 1,
                max_429_retries,
                raw_retry_after,
                wait_s,
                detail,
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


def _evaluate_hidden_checks(
    *,
    task: EvalTaskSpec,
    modified_workspace: Path,
    evals_root: Path,
) -> bool | None:
    """Copy final workspace into a fresh sandbox, run hidden tests.

    Returns:
      True  - hidden checks executed and all passed.
      False - hidden checks executed and at least one failed.
      None  - hidden checks could not execute (infrastructure/missing hidden dir).
    """
    hidden_src = (evals_root / "hidden" / task.id).resolve()
    if not hidden_src.is_dir():
        return None

    verify_sandbox = _VenvLocalSandbox()
    try:
        verify_sandbox.start(str(modified_workspace))
        if verify_sandbox.work_dir is None:
            return None
        shutil.copytree(hidden_src, verify_sandbox.work_dir / "tests_hidden")
        hidden_specs = _to_check_specs(task.hidden_checks or ["pytest -q tests_hidden"])
        results = run_checks(hidden_specs, verify_sandbox)
        if not results:
            return None
        return all(r.passed for r in results)
    except Exception:
        logger.exception("Hidden check execution failed for task %s", task.id)
        return None
    finally:
        verify_sandbox.stop()


def _verify_hidden_tests(
    *,
    task: EvalTaskSpec,
    modified_workspace: Path,
    evals_root: Path,
) -> bool:
    """Copy final modified workspace into a fresh sandbox, mount hidden tests, and run them."""
    return _evaluate_hidden_checks(
        task=task,
        modified_workspace=modified_workspace,
        evals_root=evals_root,
    ) is True


def _compute_code_correct(
    *,
    visible_executed: bool,
    visible_passed: bool,
    hidden_result: bool | None,
) -> bool | Literal["unknown"]:
    if visible_executed and hidden_result is not None:
        return bool(visible_passed and hidden_result)
    if (visible_executed and not visible_passed) or hidden_result is False:
        return False
    return "unknown"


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
        raw_adapter = OpenAICompatibleAdapter(
            base_url=base_url,
            api_key=api_key,
            max_retries=0,
            transport=transport,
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
    visible_executed = False
    hidden_result: bool | None = None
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
            visible_executed = True
            visible_passed = True
        else:
            try:
                vis_results = run_checks(check_specs, agent_sandbox)
                if vis_results:
                    visible_executed = True
                    visible_passed = all(r.passed for r in vis_results)
            except Exception:
                logger.exception("Visible check execution failed for task %s", task.id)
                visible_executed = False
                visible_passed = False

        hidden_result = _evaluate_hidden_checks(
            task=task,
            modified_workspace=agent_sandbox.work_dir,
            evals_root=evals_root,
        )
    finally:
        agent_sandbox.stop()

    hidden_passed = hidden_result is True
    code_correct = _compute_code_correct(
        visible_executed=visible_executed,
        visible_passed=visible_passed,
        hidden_result=hidden_result,
    )
    run_status: Literal["done", "blocked", "failed"] = run_result.status

    recorded_events = read_events(log_path)
    completed_by: Literal["finish", "text_fallback", "none"] = "none"
    if run_status == "done":
        for event in reversed(recorded_events):
            if event.kind == EventKind.CHECKPOINT and event.data.get("stage") == "completion":
                val = str(event.data.get("completed_by") or "none")
                if val in ("finish", "text_fallback"):
                    completed_by = val  # type: ignore[assignment]
                break

    passed = run_status == "done" and completed_by != "none" and code_correct is True
    end_kind = EventKind.DONE if passed else EventKind.ERROR
    logger.emit(
        end_kind,
        {
            "task_id": task.id,
            "status": run_status,
            "run_status": run_status,
            "code_correct": code_correct,
            "completed_by": completed_by,
            "visible_passed": visible_passed,
            "hidden_passed": hidden_passed,
            "total_tokens": meter.total_tokens,
            "cost_usd": meter.total_cost_usd,
            "cost_inr": meter.total_cost_inr,
            "changed_files": run_result.changed_files,
            "reason": run_result.reason,
        },
    )

    last_model_message = ""
    for event in reversed(recorded_events):
        if (
            event.kind == EventKind.MODEL_CALL
            and not event.data.get("rejected")
            and event.data.get("text")
        ):
            last_model_message = str(event.data["text"])
            break

    return FirstRunResult(
        task_id=task.id,
        model_alias=model_alias,
        model_id=model_id,
        run_id=resolved_run_id,
        status=run_status,
        run_status=run_status,
        code_correct=code_correct,
        visible_passed=visible_passed,
        hidden_passed=hidden_passed,
        passed=passed,
        completed_by=completed_by,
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


def _is_daily_quota_failure(exc: BaseException | None, reason: str) -> bool:
    if isinstance(exc, DailyQuotaExceededError):
        return True
    if not reason:
        return False
    return is_daily_quota_error(reason)


def _failed_task_result(
    *,
    task_id: str,
    model_alias: str,
    model_id: str,
    reason: str,
    log_dir: Path,
    duration_s: float = 0.0,
) -> FirstRunResult:
    run_id = f"run_{task_id}_{uuid.uuid4().hex[:8]}"
    log_path = log_dir / f"{run_id}.jsonl"
    logger = JsonlEventLogger(log_path, run_id=run_id, project_id="first-runs")
    logger.emit(
        EventKind.SESSION_STARTED,
        {"task_id": task_id, "model_alias": model_alias, "model_id": model_id},
        step=0,
    )
    logger.emit(
        EventKind.ERROR,
        {
            "task_id": task_id,
            "status": "failed",
            "run_status": "failed",
            "code_correct": "unknown",
            "completed_by": "none",
            "visible_passed": False,
            "hidden_passed": False,
            "reason": reason,
        },
    )
    return FirstRunResult(
        task_id=task_id,
        model_alias=model_alias,
        model_id=model_id,
        run_id=run_id,
        status="failed",
        run_status="failed",
        code_correct="unknown",
        visible_passed=False,
        hidden_passed=False,
        passed=False,
        completed_by="none",
        total_tokens=0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        cost_inr=0.0,
        duration_s=duration_s,
        log_path=str(log_path),
        reason=reason,
    )


def run_first_three(
    *,
    model_alias: str = "cheap-coder",
    task_ids: Sequence[str] = FIRST_THREE_TASKS,
    adapter_factory: Callable[[str], ModelAdapter] | None = None,
    use_fake: bool = False,
    log_dir: Path = Path(".harness_logs"),
    base_url: str = DEFAULT_GROQ_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    max_429_retries: int = 3,
    inter_task_delay_s: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ModelComparison:
    """Run eval tasks sequentially on one model with fault tolerance and quota stop."""
    results: list[FirstRunResult] = []
    tasks_not_run: list[str] = []
    stopped_reason = ""
    delay = max(0.0, inter_task_delay_s)

    for idx, task_id in enumerate(task_ids):
        if idx > 0 and delay > 0:
            sleep_fn(delay)
        started = time.monotonic()
        try:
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
        except Exception as exc:  # noqa: BLE001 - isolate task crash from batch
            reason = f"{type(exc).__name__}: {exc}"
            res = _failed_task_result(
                task_id=task_id,
                model_alias=model_alias,
                model_id=model_alias,
                reason=reason,
                log_dir=log_dir,
                duration_s=time.monotonic() - started,
            )
            results.append(res)
            if _is_daily_quota_failure(exc, str(exc)):
                stopped_reason = reason
                tasks_not_run = list(task_ids[idx + 1 :])
                break
            continue

        results.append(res)
        if _is_daily_quota_failure(None, res.reason):
            stopped_reason = res.reason
            tasks_not_run = list(task_ids[idx + 1 :])
            break

    solved = sum(1 for r in results if r.passed)
    total = len(task_ids)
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
        tasks_not_run=tasks_not_run,
        stopped_reason=stopped_reason,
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
    parser.add_argument(
        "--task-delay-s",
        type=float,
        default=0.0,
        help="Pause in seconds between consecutive tasks.",
    )
    return parser


def main(argv: list[str] | None = None, *, stdout: TextIO | None = None) -> int:
    out = stdout or sys.stdout
    args = _build_parser().parse_args(argv)
    aliases = ("cheap-coder", "strong-planner") if args.model == "both" else (args.model,)
    task_ids = FIRST_THREE_TASKS if args.task == "all" else (args.task,)
    log_dir = Path(args.log_dir)

    all_passed = True
    for alias in aliases:
        comparison = run_first_three(
            model_alias=alias,
            task_ids=task_ids,
            use_fake=args.fake,
            log_dir=log_dir,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            max_429_retries=args.max_429_retries,
            inter_task_delay_s=args.task_delay_s,
        )
        for res in comparison.results:
            cost_str = format_cost(res.cost_usd, res.cost_inr)
            print(
                f"[{alias} ({res.model_id})] {res.task_id}: "
                f"passed={res.passed} code_correct={res.code_correct} "
                f"(visible={res.visible_passed}, hidden={res.hidden_passed}) "
                f"completed_by={res.completed_by} run_status={res.run_status} "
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

        if comparison.tasks_not_run:
            all_passed = False
            print(
                f"  stopped_early: {comparison.stopped_reason}",
                file=out,
            )
            print(
                f"  tasks_not_run: {', '.join(comparison.tasks_not_run)}",
                file=out,
            )

        total_cost = format_cost(comparison.total_cost_usd, comparison.total_cost_inr)
        print(
            f"Summary [{alias}]: solved={comparison.solved_count}/{comparison.total_count} "
            f"tokens={comparison.total_tokens} "
            f"cost={total_cost} time={comparison.total_duration_s:.2f}s",
            file=out,
        )

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
