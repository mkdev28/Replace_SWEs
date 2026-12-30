import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import TextIO

from pydantic import BaseModel, Field

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.adapters.openai_compat import OpenAICompatibleAdapter
from backend.harness.events.jsonl import JsonlEventLogger
from backend.harness.loop.runner import run_agent
from backend.harness.tools import (
    Dispatcher,
    ReadTool,
    SearchTool,
    ToolRegistry,
)
from backend.harness.tools.finish import FinishTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext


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


class AllowAllPolicy:
    """Permissive placeholder policy until M14 policy engine is wired."""

    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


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


def _build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(SearchTool())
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
    return parser


def run_cli(
    argv: list[str] | None = None,
    *,
    stdout: TextIO | None = None,
) -> int:
    """Parse CLI arguments, run one task, write JSONL events, and return exit code."""
    out = stdout or sys.stdout
    args = _build_parser().parse_args(argv)

    run_id = args.run_id or f"run_{uuid.uuid4().hex[:8]}"
    workspace = str(Path(args.workspace).resolve())
    log_path = (
        Path(args.log_file)
        if args.log_file is not None
        else Path(args.log_dir) / f"{run_id}.jsonl"
    )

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

    registry = _build_registry()
    logger = JsonlEventLogger(
        log_path,
        run_id=run_id,
        project_id=args.project_id,
    )
    config = AgentConfig(
        name="developer",
        model=args.model,
        prompt="prompts/developer.md",
        tools=[t.name for t in registry.list_tools()],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=args.max_steps),
        checks=[],
        output_model="CliFinishOutput",
    )
    ctx = RunContext(
        model=adapter,
        tools=Dispatcher(registry),
        policy=AllowAllPolicy(),
        events=logger,
    )
    inputs = TaskInput(task_id=args.task_id, instruction=args.task)

    logger.emit(
        EventKind.SESSION_STARTED,
        {"task_id": args.task_id, "workspace": workspace, "model": args.model},
        step=0,
    )
    result = run_agent(
        config,
        inputs,
        ctx,
        workspace=workspace,
        run_id=run_id,
        emit_terminal=False,
    )

    end_kind = EventKind.DONE if result.status == "done" else EventKind.ERROR
    logger.emit(
        end_kind,
        {
            "status": result.status,
            "summary": result.summary,
            "reason": result.reason,
            "tokens_used": result.tokens_used,
        },
    )

    print(
        f"run_id={result.run_id} status={result.status} "
        f"tokens={result.tokens_used} log={log_path}",
        file=out,
    )
    if result.summary:
        print(f"summary: {result.summary}", file=out)
    if result.reason:
        print(f"reason: {result.reason}", file=out)
    return 0 if result.status == "done" else 1


def main() -> int:
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
