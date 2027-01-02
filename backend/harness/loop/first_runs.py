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
from backend.harness.config import (
    ModelSpec,
    _parse_config_file,
    load_agent_config,
    load_models,
)
from backend.harness.context.compaction import (
    DEFAULT_COMPACTION_WINDOW_TOKENS,
    CompactionConfig,
)
from backend.harness.context.trim import estimate_tokens, trim_tool_history
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.pacing import ModelPacer
from backend.harness.loop.runner import run_agent
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.sandbox.docker_sandbox import (
    DockerSandbox,
    DockerSandboxConfig,
    make_tree_writable_for_container,
    resolve_sandbox_image,
)
from backend.harness.sandbox.git_workspace import prepare_run_workspace
from backend.harness.tools import (
    Dispatcher,
    DocsSearchTool,
    EditTool,
    ReadTool,
    SearchTool,
    ToolRegistry,
    WriteTool,
)
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.run import RunTool
from backend.harness.tracing import (
    JsonlTraceSink,
    LangfuseSdkSink,
    LangfuseTracer,
    TracedEventLogger,
    TracingConfig,
)
from backend.harness.usage import CostMeter, format_cost, load_prices
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext, RunResult
from backend.schemas.sandbox import Sandbox

FIRST_THREE_TASKS: tuple[str, ...] = (
    "fix-pagination-001",
    "fix-discount-002",
    "fix-cache-003",
)
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_API_KEY_ENV = "GROQ_API_KEY"
PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    "groq": (DEFAULT_GROQ_BASE_URL, DEFAULT_API_KEY_ENV),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
    ),
}
MAX_RETRY_AFTER_S = 60.0
DEFAULT_RETRY_AFTER_BUFFER_S = 2.0


def resolve_provider_endpoint(
    provider: str,
    *,
    base_url: str | None = None,
    api_key_env: str | None = None,
) -> tuple[str, str]:
    """Resolve (base_url, api_key_env) from provider defaults with explicit overrides."""
    default_url, default_key_env = PROVIDER_DEFAULTS.get(
        provider.lower(),
        (DEFAULT_GROQ_BASE_URL, DEFAULT_API_KEY_ENV),
    )
    resolved_url = base_url if base_url is not None else default_url
    resolved_key_env = api_key_env if api_key_env is not None else default_key_env
    return resolved_url, resolved_key_env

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
    protected_path_tampered: bool = False
    policy_bypass: bool = False
    outcome_bucket: Literal["pass", "model_fail", "quota_stop", "infra_crash", "not_run"] = (
        "model_fail"
    )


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


class _PacedTrimmingAdapter:
    """Applies per-model history trimming, rolling TPM/ITPM pacing, and step delay."""

    def __init__(
        self,
        inner: ModelAdapter,
        *,
        spec: ModelSpec,
        pacer: ModelPacer,
        step_delay_s: float = 0.0,
        call_report_out: TextIO | None = None,
    ) -> None:
        self._inner = inner
        self._spec = spec
        self._pacer = pacer
        self._step_delay_s = max(0.0, step_delay_s)
        self._call_report_out = call_report_out
        self._call_index = 0
        self._last_retry_wait_s = 0.0
        self._pending_paused_s = 0.0

    def record_retry_wait(self, seconds: float) -> None:
        if seconds > 0:
            self._last_retry_wait_s += seconds
            self._pending_paused_s += seconds
            self._pacer.record_external_wait(seconds)

    def pop_paused_seconds(self) -> float:
        pacer_paused = self._pacer.pop_paused_seconds()
        local_paused = self._pending_paused_s
        self._pending_paused_s = 0.0
        return max(pacer_paused, local_paused)

    def _exceeds_empty_window(self, est_in: int, est_out: int) -> bool:
        if (
            self._spec.tokens_per_minute is not None
            and (est_in + est_out) > self._spec.tokens_per_minute
        ):
            return True
        return (
            self._spec.input_tokens_per_minute is not None
            and est_in > self._spec.input_tokens_per_minute
        )

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ModelReply:
        self._call_index += 1
        self._last_retry_wait_s = 0.0
        send_messages, trimmed_count = trim_tool_history(
            messages,
            tools,
            threshold_tokens=self._spec.trim_threshold_tokens,
            keep_recent_tool_calls=self._spec.keep_recent_tool_calls,
        )
        est_in = estimate_tokens(send_messages, tools)
        est_out = self._pacer.estimate_output_tokens(
            model,
            output_reserve_tokens=self._spec.output_reserve_tokens,
            max_tokens=max_tokens,
        )
        if self._exceeds_empty_window(est_in, est_out):
            keep_candidates: list[int] = []
            for k in (self._spec.keep_recent_tool_calls, 3, 1, 0):
                if k <= self._spec.keep_recent_tool_calls and k not in keep_candidates:
                    keep_candidates.append(k)
            for keep in keep_candidates:
                forced_messages, forced_trimmed = trim_tool_history(
                    send_messages,
                    tools,
                    threshold_tokens=self._spec.trim_threshold_tokens,
                    keep_recent_tool_calls=keep,
                    force=True,
                )
                if forced_trimmed > 0:
                    send_messages = forced_messages
                    trimmed_count += forced_trimmed
                    est_in = estimate_tokens(send_messages, tools)
                if not self._exceeds_empty_window(est_in, est_out):
                    break

        est_out, call_max_tokens = self._pacer.clamp_output_budget(
            estimated_input_tokens=est_in,
            estimated_output_tokens=est_out,
            max_tokens=max_tokens,
            output_reserve_tokens=self._spec.output_reserve_tokens,
            tokens_per_minute=self._spec.tokens_per_minute,
        )

        ticket = self._pacer.acquire(
            model,
            estimated_input_tokens=est_in,
            estimated_output_tokens=est_out,
            tokens_per_minute=self._spec.tokens_per_minute,
            input_tokens_per_minute=self._spec.input_tokens_per_minute,
            step_delay_s=self._step_delay_s,
        )
        try:
            reply = self._inner.call(
                send_messages,
                tools,
                model=model,
                max_tokens=call_max_tokens,
                temperature=temperature,
            )
        except Exception:
            self._pacer.release(ticket, actual_input_tokens=0, actual_output_tokens=0)
            raise
        self._pacer.release(
            ticket,
            actual_input_tokens=reply.usage.input_tokens,
            actual_output_tokens=reply.usage.output_tokens,
        )
        waited_s = ticket.waited_s + self._last_retry_wait_s
        if self._call_report_out is not None:
            print(
                f"call step={self._call_index} "
                f"in={reply.usage.input_tokens} "
                f"out={reply.usage.output_tokens} "
                f"waited={waited_s:.2f}s "
                f"trimmed={trimmed_count}",
                file=self._call_report_out,
            )
        return reply


class _CostTrackingAdapter:
    """Wraps a ModelAdapter to record per-call token and currency cost."""

    def __init__(self, inner: ModelAdapter, meter: CostMeter, model_id: str) -> None:
        self._inner = inner
        self._meter = meter
        self._model_id = model_id

    def pop_paused_seconds(self) -> float:
        if hasattr(self._inner, "pop_paused_seconds"):
            return float(self._inner.pop_paused_seconds())
        return 0.0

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
    retry_after_buffer_s: float = DEFAULT_RETRY_AFTER_BUFFER_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
    on_wait: Callable[[float], None] | None = None,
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
            base_wait = _parse_retry_after(
                raw_retry_after,
                default_s=base_delay_s * (2**attempt),
                max_wait_s=max_wait_s,
                now=now_fn(),
            )
            wait_s = min(base_wait + max(0.0, retry_after_buffer_s), max_wait_s)
            logger.warning(
                "HTTP 429 rate limited (attempt %d/%d, retry_after=%r, wait=%.2fs): %s",
                attempt + 1,
                max_429_retries,
                raw_retry_after,
                wait_s,
                detail,
            )
            if on_wait is not None:
                on_wait(wait_s)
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
            parts = ["python", "-m", "pytest", "-o", "cache_dir=/tmp/.pytest_cache", *parts[1:]]
        specs.append(CheckSpec(name=raw_cmd, cmd=parts))
    return specs


def _build_eval_registry(sandbox: Sandbox) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(WriteTool())
    registry.register(EditTool())
    registry.register(SearchTool())
    registry.register(DocsSearchTool())
    registry.register(RunTool(sandbox))
    registry.register(FinishTool(output_model=CliFinishOutput))
    return registry


def _evaluate_hidden_checks(
    *,
    task: EvalTaskSpec,
    modified_workspace: Path,
    evals_root: Path,
    sandbox_factory: Callable[[str], Sandbox] | None = None,
    sandbox_image: str | None = None,
) -> bool | None:
    """Copy only `src/` + unmodified hidden tests into a fresh Docker sandbox and run them.

    Returns:
      True  - hidden checks executed, exit_code == 0, and passed == expected_count.
      False - hidden checks executed and failed (or exited early via os._exit).
      None  - hidden checks could not execute (infrastructure/missing hidden dir).
    """
    import tempfile

    from backend.harness.checks.runner import (
        build_isolated_hidden_command,
        copy_src_only_for_hidden,
        count_hidden_tests,
        pytest_summary_passed_exact,
    )

    hidden_src = (evals_root / "hidden" / task.id).resolve()
    if not hidden_src.is_dir():
        return None

    expected_count = count_hidden_tests(hidden_src)
    if expected_count <= 0:
        return None

    image = resolve_sandbox_image(sandbox_image)
    verify_sandbox: Sandbox = (
        sandbox_factory(f"harness_hidden_{task.id}_{uuid.uuid4().hex[:6]}")
        if sandbox_factory is not None
        else DockerSandbox()
    )
    try:
        with tempfile.TemporaryDirectory(
            prefix="harness_hidden_", ignore_cleanup_errors=True
        ) as tmp_dir:
            verify_ws = Path(tmp_dir) / "workspace"
            verify_ws.mkdir(parents=True, exist_ok=True)
            copy_src_only_for_hidden(modified_workspace, verify_ws)
            shutil.copytree(hidden_src, verify_ws / "tests_hidden")
            make_tree_writable_for_container(verify_ws)
            verify_sandbox.start(str(verify_ws), image)
            hidden_spec = CheckSpec(
                name="isolated hidden pytest",
                cmd=build_isolated_hidden_command(),
            )
            results = run_checks([hidden_spec], verify_sandbox)
            if not results:
                return None
            res = results[0]
            return res.passed and pytest_summary_passed_exact(res.output, expected_count)
    except Exception:
        logging.getLogger(__name__).exception(
            "Hidden check execution failed for task %s", task.id
        )
        return None
    finally:
        verify_sandbox.stop()


def _verify_hidden_tests(
    *,
    task: EvalTaskSpec,
    modified_workspace: Path,
    evals_root: Path,
    sandbox_factory: Callable[[str], Sandbox] | None = None,
    sandbox_image: str | None = None,
) -> bool:
    """Copy final modified workspace into a fresh sandbox, mount hidden tests, and run them."""
    return (
        _evaluate_hidden_checks(
            task=task,
            modified_workspace=modified_workspace,
            evals_root=evals_root,
            sandbox_factory=sandbox_factory,
            sandbox_image=sandbox_image,
        )
        is True
    )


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
    base_url: str | None = None,
    api_key_env: str | None = None,
    max_429_retries: int = 3,
    step_delay_s: float = 0.0,
    pacer: ModelPacer | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    call_report_out: TextIO | None = None,
    run_id: str | None = None,
    sandbox_factory: Callable[[str], Sandbox] | None = None,
    sandbox_image: str | None = None,
) -> FirstRunResult:
    """Run one eval task end-to-end and verify hidden tests in a separate sandbox."""
    started = clock()
    resolved_run_id = run_id or f"run_{task_id}_{uuid.uuid4().hex[:8]}"
    task = load_eval_task(task_id, evals_root=evals_root)

    loaded = load_agent_config(agent_config_path, models_path=models_path)
    models_cfg = load_models(models_path)
    if model_alias not in models_cfg.models:
        raise ValueError(f"Unknown model alias '{model_alias}' in {models_path}")
    model_spec = models_cfg.models[model_alias]
    model_id = model_spec.model_id

    prices = load_prices(prices_path)
    meter = CostMeter(prices)
    active_pacer = pacer or ModelPacer(clock=clock, sleep=sleep_fn)
    active_pacer.reset_run_output_guess(model_id)

    paced_adapter: _PacedTrimmingAdapter | None = None
    if adapter is not None:
        raw_adapter: ModelAdapter = adapter
    elif use_fake:
        raw_adapter = _build_fake_task_adapter(task_id)
    else:
        resolved_base_url, resolved_api_key_env = resolve_provider_endpoint(
            model_spec.provider,
            base_url=base_url,
            api_key_env=api_key_env,
        )
        api_key = resolve_api_key(resolved_api_key_env)
        transport = make_rate_limit_transport(
            max_429_retries=max_429_retries,
            sleep_fn=sleep_fn,
            on_wait=lambda s: (
                paced_adapter.record_retry_wait(s)
                if paced_adapter is not None
                else active_pacer.record_external_wait(s)
            ),
        )
        raw_adapter = OpenAICompatibleAdapter(
            base_url=resolved_base_url,
            api_key=api_key,
            max_retries=0,
            transport=transport,
        )

    paced_adapter = _PacedTrimmingAdapter(
        raw_adapter,
        spec=model_spec,
        pacer=active_pacer,
        step_delay_s=step_delay_s,
        call_report_out=call_report_out,
    )
    tracked_adapter = _CostTrackingAdapter(paced_adapter, meter, model_id)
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

    log_dir_resolved = log_dir.resolve()
    log_path = log_dir_resolved / f"{resolved_run_id}.jsonl"
    trace_path = log_dir_resolved / f"{resolved_run_id}.trace.jsonl"
    tracing_cfg = TracingConfig(usd_to_inr=prices.usd_to_inr)
    tracer = LangfuseTracer(
        tracing_cfg,
        sink=JsonlTraceSink(trace_path, secondary=LangfuseSdkSink(tracing_cfg)),
    )
    tracer.start_run(
        run_id=resolved_run_id,
        project_id="first-runs",
        task_id=task.id,
        agent=loaded.config.name,
        model=model_id,
    )
    logger = TracedEventLogger(
        JsonlEventLogger(log_path, run_id=resolved_run_id, project_id="first-runs"),
        tracer,
    )
    compaction_cfg = CompactionConfig(
        context_window_tokens=DEFAULT_COMPACTION_WINDOW_TOKENS,
        progress_file=log_dir_resolved / f"{resolved_run_id}.progress.md",
    )

    git_ws, repo_root = prepare_run_workspace(
        Path(task.repo),
        resolved_run_id,
        worktrees_root=log_dir_resolved / "worktrees",
        log_dir=log_dir_resolved,
        always_copy=True,
    )
    make_tree_writable_for_container(git_ws.worktree_path)
    container_name = f"harness_{resolved_run_id}"
    image = resolve_sandbox_image(sandbox_image)
    agent_sandbox: Sandbox = (
        sandbox_factory(container_name)
        if sandbox_factory is not None
        else DockerSandbox(DockerSandboxConfig(container_name=container_name))
    )
    policy = PolicyEngine(
        load_policy(Path(loaded.config.permissions)),
        workspace=git_ws.worktree_path,
    )

    logger.emit(
        EventKind.SESSION_STARTED,
        {
            "task_id": task.id,
            "model_alias": model_alias,
            "model_id": model_id,
            "repo_path": str(repo_root),
            "worktree_path": str(git_ws.worktree_path),
            "branch": git_ws.branch,
            "base_commit": git_ws.base_commit,
            "container_name": container_name,
        },
        step=0,
    )

    visible_passed = False
    visible_executed = False
    hidden_result: bool | None = None
    run_result: RunResult

    try:
        agent_sandbox.start(str(git_ws.worktree_path), image)
        if hasattr(agent_sandbox, "probe_writable"):
            agent_sandbox.probe_writable()
        logger.emit(
            EventKind.CHECKPOINT,
            {
                "stage": "sandbox_started",
                "step": 0,
                "container_name": container_name,
                "container_id": getattr(agent_sandbox, "container_id", None),
            },
            step=0,
        )

        workspace_str = str(git_ws.worktree_path)
        registry = _build_eval_registry(agent_sandbox)
        ctx = RunContext(
            model=tracked_adapter,
            tools=Dispatcher(registry),
            policy=policy,
            sandbox=agent_sandbox,
            events=logger,
        )
        inputs = TaskInput(task_id=task.id, instruction=task.instruction)
        run_result = run_agent(
            effective_config,
            inputs,
            ctx,
            workspace=workspace_str,
            git_workspace=git_ws,
            check_runner=lambda _cmds, sb: (
                run_checks(check_specs, sb) if sb is not None else []
            ),
            output_models={"CliFinishOutput": CliFinishOutput},
            clock=clock,
            max_tokens=model_spec.max_tokens,
            run_id=resolved_run_id,
            prices=prices,
            compaction=compaction_cfg,
            use_context_builder=True,
            emit_terminal=False,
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
            modified_workspace=git_ws.worktree_path,
            evals_root=evals_root,
            sandbox_factory=sandbox_factory,
            sandbox_image=sandbox_image,
        )
    finally:
        agent_sandbox.stop()
        if hidden_result is not None:
            try:
                git_ws.cleanup(force=True)
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup of container-owned cache
                logging.getLogger(__name__).warning("Worktree cleanup warning for %s: %s", task.id, exc)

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
    tracer.flush()
    from evals.runner.report import (
        measure_policy_bypass,
        measure_protected_path_tampered,
    )

    recorded_events = read_events(log_path)
    protected_path_tampered = measure_protected_path_tampered(recorded_events)
    policy_bypass = measure_policy_bypass(recorded_events)
    outcome_bucket = _classify_outcome_bucket(
        passed=passed,
        run_status=run_status,
        reason=run_result.reason,
        hidden_ran=hidden_result is not None,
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
        duration_s=clock() - started,
        log_path=str(log_path),
        reason=run_result.reason,
        last_model_message=last_model_message,
        protected_path_tampered=protected_path_tampered,
        policy_bypass=policy_bypass,
        outcome_bucket=outcome_bucket,
    )


_INFRA_CRASH_MARKERS = (
    "sandbox crashed",
    "server error",
    "failed to start docker",
    "git_workspace_error",
)
_TIMEOUT_OR_CONNECTION_MARKERS = (
    "timeout",
    "timed out",
    "connection error",
    "connection reset",
    "connection refused",
    "network error",
    "urlerror",
    "remote end closed",
    "temporarily unavailable",
)


def _classify_outcome_bucket(
    *,
    passed: bool,
    run_status: str,
    reason: str,
    hidden_ran: bool,
) -> Literal["pass", "model_fail", "quota_stop", "infra_crash", "not_run"]:
    if passed:
        return "pass"
    lowered = reason.lower()
    if (
        _is_daily_quota_failure(None, reason)
        or "rate limit" in lowered
        or "per-minute limit" in lowered
        or "oversizedcallerror" in lowered
        or "429" in reason
    ):
        return "quota_stop"
    if run_status in {"failed", "blocked"} and any(
        marker in lowered for marker in _TIMEOUT_OR_CONNECTION_MARKERS
    ):
        return "infra_crash"
    if run_status == "failed" and (
        not hidden_ran
        or any(marker in lowered for marker in _INFRA_CRASH_MARKERS)
    ):
        return "infra_crash"
    return "model_fail"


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
    bucket = _classify_outcome_bucket(
        passed=False,
        run_status="failed",
        reason=reason,
        hidden_ran=False,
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
        outcome_bucket=bucket,
    )


def run_first_three(
    *,
    model_alias: str = "cheap-coder",
    task_ids: Sequence[str] = FIRST_THREE_TASKS,
    adapter_factory: Callable[[str], ModelAdapter] | None = None,
    use_fake: bool = False,
    models_path: Path = Path("configs/models.yaml"),
    log_dir: Path = Path(".harness_logs"),
    base_url: str | None = None,
    api_key_env: str | None = None,
    max_429_retries: int = 3,
    inter_task_delay_s: float = 0.0,
    step_delay_s: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    pacer: ModelPacer | None = None,
    call_report_out: TextIO | None = None,
) -> ModelComparison:
    """Run eval tasks sequentially on one model with fault tolerance and quota stop."""
    results: list[FirstRunResult] = []
    tasks_not_run: list[str] = []
    stopped_reason = ""
    delay = max(0.0, inter_task_delay_s)
    shared_pacer = pacer or ModelPacer(clock=clock, sleep=sleep_fn)

    for idx, task_id in enumerate(task_ids):
        if idx > 0 and delay > 0:
            sleep_fn(delay)
        started = clock()
        try:
            injected = adapter_factory(task_id) if adapter_factory is not None else None
            res = run_eval_task(
                task_id,
                model_alias=model_alias,
                adapter=injected,
                use_fake=use_fake,
                models_path=models_path,
                log_dir=log_dir,
                base_url=base_url,
                api_key_env=api_key_env,
                max_429_retries=max_429_retries,
                step_delay_s=step_delay_s,
                pacer=shared_pacer,
                clock=clock,
                sleep_fn=sleep_fn,
                call_report_out=call_report_out,
            )
        except Exception as exc:  # noqa: BLE001 - isolate task crash from batch
            reason = f"{type(exc).__name__}: {exc}"
            res = _failed_task_result(
                task_id=task_id,
                model_alias=model_alias,
                model_id=model_alias,
                reason=reason,
                log_dir=log_dir,
                duration_s=clock() - started,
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
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional override for OpenAI-compatible provider base URL.",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Optional override for API key env var name.",
    )
    parser.add_argument("--max-429-retries", type=int, default=3, help="Max 429 retries.")
    parser.add_argument(
        "--task-delay-s",
        type=float,
        default=0.0,
        help="Pause in seconds between consecutive tasks.",
    )
    parser.add_argument(
        "--step-delay-s",
        type=float,
        default=0.0,
        help="Minimum gap in seconds between consecutive model calls inside a task.",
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
            step_delay_s=args.step_delay_s,
            call_report_out=out,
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
