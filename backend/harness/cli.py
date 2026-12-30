import argparse
import json
import os
import sys
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from pydantic import BaseModel, Field

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.adapters.openai_compat import OpenAICompatibleAdapter
from backend.harness.context.compaction import (
    DEFAULT_COMPACTION_WINDOW_TOKENS,
    CompactionConfig,
)
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.resume import ResumeError, resume_run
from backend.harness.loop.runner import run_agent
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.replay import replay_run
from backend.harness.sandbox.docker_sandbox import (
    DockerSandbox,
    DockerSandboxConfig,
    make_tree_writable_for_container,
    remove_container,
    resolve_sandbox_image,
)
from backend.harness.sandbox.git_workspace import (
    GitWorkspace,
    GitWorkspaceError,
    is_git_repo,
    prepare_run_workspace,
    reopen_workspace_from_events,
)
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
from backend.harness.usage import load_prices
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext
from backend.schemas.sandbox import Sandbox


class TaskInput(BaseModel):
    """Input payload passed to run_agent from the terminal runner."""

    task_id: str
    instruction: str


class CliFinishOutput(BaseModel):
    """Structured output accepted by FinishTool in CLI runs."""

    summary: str = Field(
        min_length=1,
        description="Concise summary of the changes made and the verification result observed.",
    )


def _build_default_fake_adapter(task: str) -> FakeModelAdapter:
    return FakeModelAdapter(
        [
            ModelReply(
                text="Listing workspace before finishing.",
                tool_calls=[
                    ToolCall(id="call_1", name="read", args={"path": "."}),
                ],
                usage=Usage(input_tokens=40, output_tokens=15),
                stop_reason="tool_calls",
            ),
            ModelReply(
                text="Finishing task.",
                tool_calls=[
                    ToolCall(
                        id="call_2",
                        name="finish",
                        args={"summary": f"Completed fake run for: {task}"},
                    ),
                ],
                usage=Usage(input_tokens=50, output_tokens=20),
                stop_reason="tool_calls",
            ),
        ]
    )


def _load_script_adapter(script_path: Path) -> FakeModelAdapter:
    raw = json.loads(script_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("Script file must contain a JSON list of ModelReply objects")
    replies = [ModelReply.model_validate(item) for item in raw]
    return FakeModelAdapter(replies)


def _build_registry(sandbox: Sandbox) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(SearchTool())
    registry.register(DocsSearchTool())
    registry.register(WriteTool())
    registry.register(EditTool())
    registry.register(RunTool(sandbox))
    registry.register(FinishTool(output_model=CliFinishOutput))
    return registry


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.harness.cli",
        description="Run one harness task from the terminal and write a JSONL event log.",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Task instruction for the agent (required unless --resume or --replay).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to an existing JSONL event log to resume an interrupted run.",
    )
    parser.add_argument(
        "--replay",
        default=None,
        help="Path to an existing JSONL event log to replay offline.",
    )
    parser.add_argument("--task-id", default="cli-task-001", help="Task identifier.")
    parser.add_argument("--workspace", default=".", help="Workspace directory path.")
    parser.add_argument(
        "--log-file",
        default=None,
        help="Explicit path for the JSONL event log (overrides --log-dir).",
    )
    parser.add_argument(
        "--log-dir",
        default=".harness_logs",
        help="Directory for <run_id>.jsonl when --log-file is not set.",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use the built-in deterministic FakeModelAdapter (no network).",
    )
    parser.add_argument(
        "--script",
        default=None,
        help="Path to a JSON file containing scripted ModelReply objects.",
    )
    parser.add_argument("--model", default="llama-3.1-8b-instant", help="Model name.")
    parser.add_argument(
        "--base-url",
        default="https://api.groq.com/openai/v1",
        help="OpenAI-compatible base URL when not using --fake or --script.",
    )
    parser.add_argument(
        "--api-key-env",
        default="GROQ_API_KEY",
        help="Environment variable holding the API key for real-model calls.",
    )
    parser.add_argument("--project-id", default="local", help="Project identifier.")
    parser.add_argument("--run-id", default=None, help="Optional explicit run ID.")
    parser.add_argument("--max-steps", type=int, default=15, help="Max agent steps.")
    parser.add_argument(
        "--token-cap",
        type=int,
        default=50_000,
        help="Max total tokens per run (default: 50000).",
    )
    parser.add_argument(
        "--sandbox-image",
        default=None,
        help="Docker sandbox image (defaults to HARNESS_SANDBOX_IMAGE or harness-sandbox:check).",
    )
    parser.add_argument(
        "--cost-cap-usd",
        type=float,
        default=None,
        help="Optional per-run USD cost cap.",
    )
    parser.add_argument(
        "--context-window-tokens",
        type=int,
        default=DEFAULT_COMPACTION_WINDOW_TOKENS,
        help="Context window size for compaction (default: 6000, compacts at 75%).",
    )
    return parser


def _build_adapter(
    args: argparse.Namespace,
    *,
    task_instruction: str,
    out: TextIO,
) -> ModelAdapter | None:
    if args.script is not None:
        return _load_script_adapter(Path(args.script))
    if args.fake:
        return _build_default_fake_adapter(task_instruction)
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        print(
            f"Error: environment variable '{args.api_key_env}' is not set "
            "(pass --fake or --script for offline runs).",
            file=out,
        )
        return None
    return OpenAICompatibleAdapter(base_url=args.base_url, api_key=api_key)


def _extract_session_info(events: list[Any]) -> tuple[str, str, dict[str, Any], list[str]]:
    orig_run_id = ""
    project_id = "local"
    session_data: dict[str, Any] = {}
    container_refs: list[str] = []
    for ev in events:
        if ev.kind == EventKind.SESSION_STARTED:
            orig_run_id = ev.run_id or orig_run_id
            project_id = ev.project_id or project_id
            for k, v in ev.data.items():
                if v is not None and v != "":
                    session_data[k] = v
            cname = ev.data.get("container_name")
            if isinstance(cname, str) and cname:
                container_refs.append(cname)
        elif ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "sandbox_started":
            for key in ("container_name", "container_id"):
                val = ev.data.get(key)
                if isinstance(val, str) and val and val not in container_refs:
                    container_refs.append(val)
    return orig_run_id, project_id, session_data, container_refs


def _run_resume(
    args: argparse.Namespace,
    *,
    out: TextIO,
    sandbox_factory: Callable[[str], Sandbox] | None,
) -> int:
    resume_path = Path(args.resume).resolve()
    events = read_events(resume_path)
    if not events:
        print(f"Error: event log is empty or missing at {resume_path}.", file=out)
        return 2

    orig_run_id, project_id, session_data, container_refs = _extract_session_info(events)
    if not orig_run_id:
        print(f"Error: no session_started event found in {resume_path}.", file=out)
        return 2

    task_id = str(session_data.get("task_id") or args.task_id)
    instruction = str(args.task or session_data.get("instruction") or f"Resume task {task_id}")
    model_name = str(session_data.get("model") or args.model)
    repo_path = str(session_data.get("repo_path") or args.workspace)
    worktree_path = session_data.get("worktree_path")

    adapter = _build_adapter(args, task_instruction=instruction, out=out)
    if adapter is None:
        return 2

    if sandbox_factory is None:
        for ref in container_refs:
            remove_container(ref)

    try:
        git_ws = reopen_workspace_from_events(
            repo_path,
            orig_run_id,
            events,
            worktree_dir=str(worktree_path) if worktree_path else None,
        )
    except GitWorkspaceError as exc:
        print(f"Error: {exc}", file=out)
        return 2

    make_tree_writable_for_container(git_ws.worktree_path)
    container_name = f"harness_{orig_run_id}_resume_{uuid.uuid4().hex[:6]}"
    image = resolve_sandbox_image(args.sandbox_image)
    sandbox: Sandbox = (
        sandbox_factory(container_name)
        if sandbox_factory is not None
        else DockerSandbox(DockerSandboxConfig(container_name=container_name))
    )

    prices_path = Path("configs/prices.yaml")
    prices = load_prices(prices_path) if prices_path.is_file() else None
    tracing_cfg = TracingConfig(usd_to_inr=prices.usd_to_inr if prices else 95.0)
    trace_path = resume_path.with_suffix(".trace.jsonl")
    tracer = LangfuseTracer(
        tracing_cfg,
        sink=JsonlTraceSink(trace_path, secondary=LangfuseSdkSink(tracing_cfg)),
    )
    tracer.start_run(
        run_id=orig_run_id,
        project_id=project_id,
        task_id=task_id,
        agent="developer",
        model=model_name,
    )
    raw_logger = JsonlEventLogger(
        resume_path,
        run_id=orig_run_id,
        project_id=project_id,
    )
    logger = TracedEventLogger(raw_logger, tracer)
    policy = PolicyEngine(
        load_policy(Path("policies/developer.yaml")),
        workspace=git_ws.worktree_path,
    )
    compaction_cfg = CompactionConfig(
        context_window_tokens=args.context_window_tokens,
        progress_file=resume_path.with_suffix(".progress.md"),
    )

    try:
        sandbox.start(str(git_ws.worktree_path), image)
        if hasattr(sandbox, "probe_writable"):
            sandbox.probe_writable()

        registry = _build_registry(sandbox)
        saved_limits = session_data.get("limits")
        if isinstance(saved_limits, dict):
            resumed_limits = Limits(
                max_steps=int(saved_limits.get("max_steps", args.max_steps)),
                token_cap=int(saved_limits.get("token_cap", args.token_cap)),
                wall_seconds=float(saved_limits.get("wall_seconds", Limits().wall_seconds)),
                cost_cap_usd=saved_limits.get("cost_cap_usd", args.cost_cap_usd),
            )
        else:
            resumed_limits = Limits(
                max_steps=args.max_steps,
                token_cap=args.token_cap,
                cost_cap_usd=args.cost_cap_usd,
            )
        config = AgentConfig(
            name="developer",
            model=model_name,
            prompt="prompts/developer.md",
            tools=[t.name for t in registry.list_tools()],
            permissions="policies/developer.yaml",
            limits=resumed_limits,
            checks=[],
            output_model="CliFinishOutput",
        )
        ctx = RunContext(
            model=adapter,
            tools=Dispatcher(registry),
            policy=policy,
            sandbox=sandbox,
            events=logger,
        )
        inputs = TaskInput(task_id=task_id, instruction=instruction)
        logger.emit(
            EventKind.CHECKPOINT,
            {
                "stage": "sandbox_started",
                "container_name": container_name,
                "container_id": getattr(sandbox, "container_id", None),
            },
        )
        try:
            result = resume_run(
                resume_path,
                config,
                inputs,
                ctx,
                workspace=str(git_ws.worktree_path),
                git_workspace=git_ws,
                project_id=project_id,
                prices=prices,
                compaction=compaction_cfg,
                emit_terminal=False,
            )
        except ResumeError as exc:
            print(f"Error: {exc}", file=out)
            return 2
    finally:
        sandbox.stop()

    end_kind = EventKind.DONE if result.status == "done" else EventKind.ERROR
    logger.emit(
        end_kind,
        {
            "status": result.status,
            "summary": result.summary,
            "reason": result.reason,
            "tokens_used": result.tokens_used,
            "worktree_path": str(git_ws.worktree_path),
            "branch": git_ws.branch,
        },
    )
    tracer.flush()

    print(
        f"run_id={result.run_id} status={result.status} "
        f"tokens={result.tokens_used} log={resume_path}",
        file=out,
    )
    print(f"worktree={git_ws.worktree_path} branch={git_ws.branch}", file=out)
    if result.summary:
        print(f"summary: {result.summary}", file=out)
    if result.reason:
        print(f"reason: {result.reason}", file=out)
    return 0 if result.status == "done" else 1


def _run_replay(
    args: argparse.Namespace,
    *,
    out: TextIO,
    sandbox_factory: Callable[[str], Sandbox] | None,
) -> int:
    replay_path = Path(args.replay).resolve()
    events = read_events(replay_path)
    if not events:
        print(f"Error: event log is empty or missing at {replay_path}.", file=out)
        return 2

    orig_run_id, project_id, session_data, _ = _extract_session_info(events)
    task_id = str(session_data.get("task_id") or args.task_id)
    instruction = str(args.task or session_data.get("instruction") or f"Replay task {task_id}")
    model_name = str(session_data.get("model") or args.model)
    repo_path = str(session_data.get("repo_path") or args.workspace)
    base_commit = session_data.get("base_commit")

    prices_path = Path("configs/prices.yaml")
    prices = load_prices(prices_path) if prices_path.is_file() else None
    compaction_cfg = CompactionConfig(
        context_window_tokens=args.context_window_tokens,
    )

    with tempfile.TemporaryDirectory(
        prefix="harness_replay_ws_", ignore_cleanup_errors=True
    ) as tmp_ws:
        ws_path = Path(tmp_ws) / "ws"
        git_ws: GitWorkspace | None = None
        if isinstance(base_commit, str) and base_commit.strip() and is_git_repo(repo_path):
            replay_wt_id = f"{orig_run_id or 'run'}_replay_{uuid.uuid4().hex[:6]}"
            git_ws = GitWorkspace.create(repo_path, replay_wt_id, worktree_dir=ws_path)
            git_ws.restore(base_commit.strip())
        else:
            ws_path.mkdir(parents=True, exist_ok=True)
        make_tree_writable_for_container(ws_path)
        container_name = f"harness_{orig_run_id or 'run'}_replay_{uuid.uuid4().hex[:6]}"
        image = resolve_sandbox_image(args.sandbox_image)
        sandbox: Sandbox = (
            sandbox_factory(container_name)
            if sandbox_factory is not None
            else DockerSandbox(DockerSandboxConfig(container_name=container_name))
        )
        policy = PolicyEngine(
            load_policy(Path("policies/developer.yaml")),
            workspace=ws_path,
        )
        try:
            sandbox.start(str(ws_path), image)
            if hasattr(sandbox, "probe_writable"):
                sandbox.probe_writable()
            registry = _build_registry(sandbox)
            config = AgentConfig(
                name="developer",
                model=model_name,
                prompt="prompts/developer.md",
                tools=[t.name for t in registry.list_tools()],
                permissions="policies/developer.yaml",
                limits=Limits(max_steps=args.max_steps, cost_cap_usd=args.cost_cap_usd),
                checks=[],
                output_model="CliFinishOutput",
            )
            inputs = TaskInput(task_id=task_id, instruction=instruction)
            res = replay_run(
                replay_path,
                config,
                inputs,
                tools=Dispatcher(registry),
                policy=policy,
                workspace=str(ws_path),
                sandbox=sandbox,
                project_id=project_id,
                prices=prices,
                compaction=compaction_cfg,
            )
        finally:
            sandbox.stop()
            if git_ws is not None:
                git_ws.cleanup(force=True)

    print(
        f"replay_run_id={res.replay_run_id} states_match={res.states_match} "
        f"replies_replayed={res.replies_replayed}",
        file=out,
    )
    if not res.states_match:
        print(
            f"original=({res.original_state.state}, step={res.original_state.step}, "
            f"in={res.original_state.input_tokens}, out={res.original_state.output_tokens}, "
            f"cost={res.original_state.cost_usd}) "
            f"replayed=({res.replay_state.state}, step={res.replay_state.step}, "
            f"in={res.replay_state.input_tokens}, out={res.replay_state.output_tokens}, "
            f"cost={res.replay_state.cost_usd})",
            file=out,
        )
    return 0 if res.states_match else 1


def run_cli(
    argv: list[str] | None = None,
    *,
    stdout: TextIO | None = None,
    sandbox_factory: Callable[[str], Sandbox] | None = None,
) -> int:
    """Parse CLI arguments, run one task in an isolated worktree + Docker sandbox, and return exit code."""
    out = stdout or sys.stdout
    args = _build_parser().parse_args(argv)

    if args.replay is not None:
        return _run_replay(args, out=out, sandbox_factory=sandbox_factory)
    if args.resume is not None:
        return _run_resume(args, out=out, sandbox_factory=sandbox_factory)
    if not args.task:
        print("Error: --task is required unless --resume or --replay is provided.", file=out)
        return 2

    run_id = args.run_id or f"run_{uuid.uuid4().hex[:8]}"
    if args.log_file is not None:
        log_path = Path(args.log_file).resolve()
        log_dir = log_path.parent if args.log_dir == ".harness_logs" else Path(args.log_dir).resolve()
    else:
        log_dir = Path(args.log_dir).resolve()
        log_path = log_dir / f"{run_id}.jsonl"
    trace_path = log_path.with_suffix(".trace.jsonl")

    adapter = _build_adapter(args, task_instruction=args.task, out=out)
    if adapter is None:
        return 2

    try:
        git_ws, repo_root = prepare_run_workspace(
            Path(args.workspace),
            run_id,
            worktrees_root=log_dir / "worktrees",
            log_dir=log_dir,
        )
    except GitWorkspaceError as exc:
        print(f"Error: {exc}", file=out)
        return 2

    make_tree_writable_for_container(git_ws.worktree_path)
    container_name = f"harness_{run_id}"
    image = resolve_sandbox_image(args.sandbox_image)
    sandbox: Sandbox = (
        sandbox_factory(container_name)
        if sandbox_factory is not None
        else DockerSandbox(DockerSandboxConfig(container_name=container_name))
    )

    prices_path = Path("configs/prices.yaml")
    prices = load_prices(prices_path) if prices_path.is_file() else None
    tracing_cfg = TracingConfig(usd_to_inr=prices.usd_to_inr if prices else 95.0)
    tracer = LangfuseTracer(
        tracing_cfg,
        sink=JsonlTraceSink(trace_path, secondary=LangfuseSdkSink(tracing_cfg)),
    )
    tracer.start_run(
        run_id=run_id,
        project_id=args.project_id,
        task_id=args.task_id,
        agent="developer",
        model=args.model,
    )
    raw_logger = JsonlEventLogger(
        log_path,
        run_id=run_id,
        project_id=args.project_id,
    )
    logger = TracedEventLogger(raw_logger, tracer)
    policy = PolicyEngine(
        load_policy(Path("policies/developer.yaml")),
        workspace=git_ws.worktree_path,
    )
    compaction_cfg = CompactionConfig(
        context_window_tokens=args.context_window_tokens,
        progress_file=log_path.with_suffix(".progress.md"),
    )

    try:
        sandbox.start(str(git_ws.worktree_path), image)
        if hasattr(sandbox, "probe_writable"):
            sandbox.probe_writable()

        registry = _build_registry(sandbox)
        config = AgentConfig(
            name="developer",
            model=args.model,
            prompt="prompts/developer.md",
            tools=[t.name for t in registry.list_tools()],
            permissions="policies/developer.yaml",
            limits=Limits(
                max_steps=args.max_steps,
                token_cap=args.token_cap,
                cost_cap_usd=args.cost_cap_usd,
            ),
            checks=[],
            output_model="CliFinishOutput",
        )
        ctx = RunContext(
            model=adapter,
            tools=Dispatcher(registry),
            policy=policy,
            sandbox=sandbox,
            events=logger,
        )
        inputs = TaskInput(task_id=args.task_id, instruction=args.task)

        session_payload: dict[str, Any] = {
            "task_id": args.task_id,
            "instruction": args.task,
            "workspace": str(git_ws.worktree_path),
            "repo_path": str(repo_root),
            "worktree_path": str(git_ws.worktree_path),
            "branch": git_ws.branch,
            "base_commit": git_ws.base_commit,
            "model": args.model,
            "container_name": container_name,
            "limits": config.limits.model_dump(),
        }
        logger.emit(EventKind.SESSION_STARTED, session_payload, step=0)
        logger.emit(
            EventKind.CHECKPOINT,
            {
                "stage": "sandbox_started",
                "step": 0,
                "container_name": container_name,
                "container_id": getattr(sandbox, "container_id", None),
            },
            step=0,
        )

        result = run_agent(
            config,
            inputs,
            ctx,
            workspace=str(git_ws.worktree_path),
            git_workspace=git_ws,
            run_id=run_id,
            project_id=args.project_id,
            prices=prices,
            compaction=compaction_cfg,
            use_context_builder=True,
            emit_terminal=False,
        )
    finally:
        sandbox.stop()

    end_kind = EventKind.DONE if result.status == "done" else EventKind.ERROR
    logger.emit(
        end_kind,
        {
            "status": result.status,
            "summary": result.summary,
            "reason": result.reason,
            "tokens_used": result.tokens_used,
            "worktree_path": str(git_ws.worktree_path),
            "branch": git_ws.branch,
        },
    )
    tracer.flush()

    print(
        f"run_id={result.run_id} status={result.status} "
        f"tokens={result.tokens_used} log={log_path}",
        file=out,
    )
    print(f"worktree={git_ws.worktree_path} branch={git_ws.branch}", file=out)
    if result.summary:
        print(f"summary: {result.summary}", file=out)
    if result.reason:
        print(f"reason: {result.reason}", file=out)
    return 0 if result.status == "done" else 1


def main() -> int:
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
