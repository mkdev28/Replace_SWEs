import argparse
import json
import os
import sys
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
from backend.harness.events.jsonl import JsonlEventLogger
from backend.harness.loop.runner import run_agent
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.sandbox.docker_sandbox import (
    DockerSandbox,
    DockerSandboxConfig,
    make_tree_writable_for_container,
    resolve_sandbox_image,
)
from backend.harness.sandbox.git_workspace import (
    GitWorkspaceError,
    prepare_run_workspace,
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
    parser.add_argument("--task", required=True, help="Task instruction for the agent.")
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


def run_cli(
    argv: list[str] | None = None,
    *,
    stdout: TextIO | None = None,
    sandbox_factory: Callable[[str], Sandbox] | None = None,
) -> int:
    """Parse CLI arguments, run one task in an isolated worktree + Docker sandbox, and return exit code."""
    out = stdout or sys.stdout
    args = _build_parser().parse_args(argv)

    run_id = args.run_id or f"run_{uuid.uuid4().hex[:8]}"
    log_dir = Path(args.log_dir).resolve()
    log_path = (
        Path(args.log_file).resolve()
        if args.log_file is not None
        else log_dir / f"{run_id}.jsonl"
    )
    trace_path = log_path.with_suffix(".trace.jsonl")

    adapter: ModelAdapter
    if args.script is not None:
        adapter = _load_script_adapter(Path(args.script))
    elif args.fake:
        adapter = _build_default_fake_adapter(args.task)
    else:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            print(
                f"Error: environment variable '{args.api_key_env}' is not set "
                "(pass --fake or --script for offline runs).",
                file=out,
            )
            return 2
        adapter = OpenAICompatibleAdapter(base_url=args.base_url, api_key=api_key)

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
            limits=Limits(max_steps=args.max_steps, cost_cap_usd=args.cost_cap_usd),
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
            "workspace": str(git_ws.worktree_path),
            "repo_path": str(repo_root),
            "worktree_path": str(git_ws.worktree_path),
            "branch": git_ws.branch,
            "base_commit": git_ws.base_commit,
            "model": args.model,
            "container_name": container_name,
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
