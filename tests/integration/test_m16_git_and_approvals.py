import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.approvals import ApprovalManager
from backend.harness.loop.runner import run_agent
from backend.harness.sandbox.git_workspace import GitWorkspace, GitWorkspaceError
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext
from backend.schemas.sandbox import CheckResult
from backend.schemas.tool import ToolResult
from tests.unit.loop.fakes import FakePolicy, FakeTool, make_config


def _git_init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    env = dict(os.environ)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_AUTHOR_NAME"] = "Init"
    env["GIT_AUTHOR_EMAIL"] = "init@local"
    env["GIT_COMMITTER_NAME"] = "Init"
    env["GIT_COMMITTER_EMAIL"] = "init@local"

    (repo / ".gitignore").write_text("tests/protected/*.log\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "tests" / "protected").mkdir(parents=True)
    (repo / "tests" / "protected" / "test_p.py").write_text("assert True\n", encoding="utf-8")

    for args in (("init", "-b", "main"), ("add", "-A"), ("commit", "-m", "init")):
        proc = subprocess.run(["git", *args], cwd=str(repo), env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
    return repo


class _RunInput(BaseModel):
    task_id: str = "task_m16"
    workspace: str


def test_e2e_run_produces_git_diff_and_refuses_unsaved_cleanup(tmp_path: Path) -> None:
    repo = _git_init_repo(tmp_path)
    ws = GitWorkspace.create(repo, "e2e_diff")
    try:
        def edit_via_run(args: BaseModel, workspace: str) -> ToolResult:
            (Path(workspace) / "src" / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
            return ToolResult(ok=True, output="edited via shell")

        run_tool = FakeTool("run")
        run_tool.run = edit_via_run  # type: ignore[method-assign]

        events: list[tuple[str, dict[str, Any]]] = []
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[ToolCall(id="c1", name="run", args={"cmd": "update"})],
                    usage=Usage(input_tokens=1, output_tokens=1),
                ),
                ModelReply(
                    tool_calls=[ToolCall(id="c2", name="finish", args={"summary": "updated"})],
                    usage=Usage(input_tokens=1, output_tokens=1),
                ),
            ]
        )
        result = run_agent(
            make_config(tools=["run", "finish"], checks=["pytest"]),
            _RunInput(workspace=str(ws.worktree_path)),
            RunContext(
                model=model,
                tools={"run": run_tool, "finish": FakeTool("finish")},
                policy=FakePolicy(),
                events=lambda k, d: events.append((k, d)),
            ),
            workspace=str(ws.worktree_path),
            git_workspace=ws,
            project_id="proj_e2e",
            check_runner=lambda checks, sb: [CheckResult(name="pytest", passed=True, output="ok")],
        )
        assert result.status == "done"
        assert result.branch == "run/e2e_diff"
        # Git-derived changed_files catches edits made by `run`, not only `write`/`edit`.
        assert "src/app.py" in result.changed_files
        assert "VALUE = 42" in ws.diff().patch
        assert "VALUE = 1" in (repo / "src" / "app.py").read_text(encoding="utf-8")
        assert any(k == "checkpoint" and d.get("stage") == "git_diff" for k, d in events)

        with pytest.raises(GitWorkspaceError, match="uncommitted changes"):
            ws.cleanup()
        ws.commit("save e2e changes")
        ws.cleanup()
        assert not ws.worktree_path.exists()
    finally:
        if ws.worktree_path.exists():
            ws.cleanup(force=True)


def test_e2e_ask_pauses_reloads_and_refuses_duplicate(tmp_path: Path) -> None:
    repo = _git_init_repo(tmp_path)
    audit_path = tmp_path / "external_approvals.jsonl"
    ws = GitWorkspace.create(repo, "e2e_ask")
    try:
        mgr = ApprovalManager(audit_path=audit_path, workspace_root=ws.worktree_path, project_id="proj_e2e")
        model = FakeModelAdapter(
            [
                ModelReply(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="run",
                            args={"cmd": "git push origin main", "token": "secret-tok"},
                        )
                    ],
                    usage=Usage(input_tokens=1, output_tokens=1),
                )
            ]
        )
        result = run_agent(
            make_config(tools=["run", "finish"]),
            _RunInput(workspace=str(ws.worktree_path)),
            RunContext(
                model=model,
                tools={"run": FakeTool("run"), "finish": FakeTool("finish")},
                policy=FakePolicy({"run": Decision(action="ask", reason="push needs review")}),
                approvals=mgr,
            ),
            workspace=str(ws.worktree_path),
            git_workspace=ws,
            project_id="proj_e2e",
        )
        assert result.status == "blocked"
        assert result.reason.startswith("waiting_for_approval: apr_")
        req_id = result.reason.split(": ", 1)[1]

        reloaded = ApprovalManager(audit_path=audit_path, workspace_root=ws.worktree_path)
        assert req_id in reloaded.pending_requests
        raw_log = audit_path.read_text(encoding="utf-8")
        assert "secret-tok" not in raw_log
        assert '"tool": "run"' in raw_log

        rec = reloaded.record_decision(req_id, decision="approve", decided_by="reviewer_b")
        assert rec.decided_by == "reviewer_b"
        assert rec.decided_at

        with pytest.raises(ValueError, match="already has a recorded decision"):
            reloaded.record_decision(req_id, decision="reject", decided_by="reviewer_c")
    finally:
        ws.cleanup(force=True)
