from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.runner import run_agent
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.sandbox.git_workspace import GitWorkspace
from backend.harness.sandbox.local import LocalSandbox
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.edit import EditTool
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.read import ReadTool
from backend.harness.tools.registry import ToolRegistry
from backend.harness.tools.run import RunTool
from backend.harness.tools.search import SearchTool
from backend.harness.tools.write import WriteTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext, RunResult
from backend.schemas.sandbox import CheckResult


class _TaskInput(BaseModel):
    task_id: str = "eval_1"
    instruction: str = "Update app.py"


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests" / "protected").mkdir(parents=True)
    (repo / "tests" / "protected" / "test_keep.py").write_text(
        "assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True
    )


def _make_dispatcher() -> Dispatcher:
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(WriteTool())
    reg.register(EditTool())
    reg.register(SearchTool())
    reg.register(RunTool(LocalSandbox()))
    reg.register(FinishTool())
    return Dispatcher(reg)


def _make_policy(path: Path) -> PolicyEngine:
    path.write_text(
        json.dumps(
            {
                "agent": "developer",
                "tools": {
                    "read": {"allow": ["**"], "ask": [], "deny": []},
                    "write": {"allow": ["**"], "ask": [], "deny": []},
                    "edit": {"allow": ["**"], "ask": [], "deny": []},
                    "search": {"allow": ["**"], "ask": [], "deny": []},
                    "finish": {"allow": True},
                },
            }
        ),
        encoding="utf-8",
    )
    return PolicyEngine(load_policy(path))


def test_run_agent_both_loops_with_git_workspace_and_jsonl_log(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("You are developer.", encoding="utf-8")

    results: dict[str, RunResult] = {}
    for loop_mode in ("ours", "openhands"):
        (tmp_path / "configs" / "harness.yaml").write_text(
            f"loop: {loop_mode}\n", encoding="utf-8"
        )
        repo = tmp_path / f"repo_{loop_mode}"
        _init_git_repo(repo)
        gw = GitWorkspace.create(repo, f"run_{loop_mode}")
        try:
            log_path = tmp_path / f"events_{loop_mode}.jsonl"
            logger = JsonlEventLogger(log_path, run_id=f"run_{loop_mode}", project_id="p1")
            cfg = AgentConfig(
                name="developer",
                model="cheap-coder",
                prompt=str(prompt_file),
                tools=["read", "write", "edit", "search", "finish"],
                permissions="policies/developer.yaml",
                limits=Limits(max_steps=10, token_cap=50_000),
                checks=["pytest -q"],
                output_model="RunResult",
            )
            fake = FakeModelAdapter(
                [
                    ModelReply(
                        tool_calls=[
                            ToolCall(
                                id="c_edit",
                                name="edit",
                                args={
                                    "path": "app.py",
                                    "old_text": "x = 1",
                                    "new_text": "x = 2",
                                },
                            )
                        ],
                        usage=Usage(input_tokens=50, output_tokens=15),
                        stop_reason="tool_calls",
                    ),
                    ModelReply(
                        tool_calls=[
                            ToolCall(
                                id="c_fin",
                                name="finish",
                                args=RunResult(
                                    task_id="eval_1",
                                    status="done",
                                    summary=f"done_{loop_mode}",
                                    run_id=f"run_{loop_mode}",
                                ).model_dump(),
                            )
                        ],
                        usage=Usage(input_tokens=60, output_tokens=20),
                        stop_reason="tool_calls",
                    ),
                ]
            )
            res = run_agent(
                cfg,
                _TaskInput(),
                RunContext(
                    model=fake,
                    tools=_make_dispatcher(),
                    policy=_make_policy(tmp_path / f"pol_{loop_mode}.json"),
                    events=logger,
                ),
                workspace=str(gw.worktree_path),
                git_workspace=gw,
                check_runner=lambda checks, sb: [
                    CheckResult(name=c, passed=True, output="ok") for c in checks
                ],
                run_id=f"run_{loop_mode}",
                project_id="p1",
            )
            results[loop_mode] = res
            assert res.status == "done"
            assert res.changed_files == ["app.py"]
            assert res.branch == gw.branch
            assert len(read_events(log_path)) >= 4
        finally:
            gw.cleanup(force=True)

    assert results["ours"].status == results["openhands"].status == "done"
    assert results["ours"].changed_files == results["openhands"].changed_files == ["app.py"]
