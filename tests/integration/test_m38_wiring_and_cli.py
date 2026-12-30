from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.cli import run_cli
from backend.harness.context.compaction import (
    DEFAULT_COMPACTION_WINDOW_TOKENS,
    CompactionConfig,
)
from backend.harness.events.jsonl import read_events
from backend.harness.loop.runner import run_agent
from backend.harness.tools import Dispatcher, ReadTool, ToolRegistry
from backend.harness.tools.finish import FinishTool
from backend.schemas.config import Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext
from backend.schemas.sandbox import ExecResult
from tests.unit.loop.fakes import FakePolicy, TaskInput, make_config


class _FakeOkSandbox:
    def __init__(self, name: str = "fake") -> None:
        self.container_id = "fake_cid"
        self.container_name = name

    def start(self, workspace: str, image: str = "") -> None:
        pass

    def probe_writable(self, timeout_s: int = 10) -> None:
        pass

    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
        return ExecResult(exit_code=0, stdout="ok", stderr="", timed_out=False, duration_s=0.01)

    def stop(self) -> None:
        pass


def test_short_run_does_not_compact_with_6000_window_and_creates_trace_file(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "main.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")

    script = [
        ModelReply(
            tool_calls=[ToolCall(id="r1", name="read", args={"path": "src/main.py"})],
            usage=Usage(input_tokens=150, output_tokens=20),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[ToolCall(id="f1", name="finish", args={"summary": "short run done"})],
            usage=Usage(input_tokens=200, output_tokens=20),
            stop_reason="tool_calls",
        ),
    ]
    script_path = tmp_path / "short.json"
    script_path.write_text(json.dumps([r.model_dump() for r in script]), encoding="utf-8")

    log_dir = tmp_path / "logs"
    rc = run_cli(
        [
            "--task",
            "Read src/main.py",
            "--workspace",
            str(ws),
            "--log-dir",
            str(log_dir),
            "--script",
            str(script_path),
            "--run-id",
            "short_cli",
        ],
        sandbox_factory=lambda name: _FakeOkSandbox(name),
    )
    assert rc == 0
    assert DEFAULT_COMPACTION_WINDOW_TOKENS == 6000

    log_path = log_dir / "short_cli.jsonl"
    trace_path = log_dir / "short_cli.trace.jsonl"
    assert trace_path.is_file()
    events = read_events(log_path)
    assert not [
        e for e in events if e.kind == EventKind.CHECKPOINT and e.data.get("stage") == "compact"
    ]
    trace_records = [
        json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert any(r["record_type"] == "trace" and r["trace_id"] == "short_cli" for r in trace_records)
    assert any(r["record_type"] == "span" and "cost_usd" in r for r in trace_records)


def test_context_builder_keeps_prefix_identical_and_respects_1200_repo_map_budget(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    for i in range(40):
        (ws / "pkg" / f"mod_{i:02d}.py").write_text(
            f"def fn_{i}_long_symbol_name():\n    pass\n", encoding="utf-8"
        )

    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())
    adapter = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="r1", name="read", args={"path": "pkg/mod_00.py"})],
                usage=Usage(input_tokens=50, output_tokens=10),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="f1",
                        name="finish",
                        args={
                            "run_id": "r_ctx",
                            "task_id": "t1",
                            "status": "done",
                            "summary": "ok",
                        },
                    )
                ],
                usage=Usage(input_tokens=60, output_tokens=10),
                stop_reason="tool_calls",
            ),
        ]
    )
    res = run_agent(
        make_config(tools=["read", "finish"], limits=Limits(max_steps=5)),
        TaskInput(),
        RunContext(model=adapter, tools=Dispatcher(reg), policy=FakePolicy()),
        workspace=str(ws),
        use_context_builder=True,
        repo_map_max_chars=1200,
        repo_map_max_files=80,
        run_id="r_ctx",
    )
    assert res.status == "done"
    assert len(adapter.calls) == 2
    assert adapter.calls[0].messages[:2] == adapter.calls[1].messages[:2]
    repo_map_msg = str(adapter.calls[0].messages[2]["content"])
    assert "## Repo Map" in repo_map_msg
    assert len(repo_map_msg) <= 1300


def test_cli_enforces_cost_cap_usd_and_compaction_triggers_on_large_history(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "big.txt").write_text("Z" * 2000, encoding="utf-8")

    # 1. Tiny cost_cap_usd via CLI suspends run as blocked.
    script = [
        ModelReply(
            tool_calls=[ToolCall(id="r1", name="read", args={"path": "big.txt"})],
            usage=Usage(input_tokens=5000, output_tokens=1000),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[ToolCall(id="f1", name="finish", args={"summary": "should not reach"})],
            usage=Usage(input_tokens=100, output_tokens=10),
            stop_reason="tool_calls",
        ),
    ]
    script_path = tmp_path / "cost_script.json"
    script_path.write_text(json.dumps([r.model_dump() for r in script]), encoding="utf-8")
    log_dir = tmp_path / "cost_logs"
    rc = run_cli(
        [
            "--task",
            "Read big.txt",
            "--workspace",
            str(ws),
            "--log-dir",
            str(log_dir),
            "--script",
            str(script_path),
            "--model",
            "openai/gpt-oss-20b",
            "--cost-cap-usd",
            "0.0001",
            "--run-id",
            "cost_cli",
        ],
        sandbox_factory=lambda name: _FakeOkSandbox(name),
    )
    assert rc == 1
    events = read_events(log_dir / "cost_cli.jsonl")
    assert any(e.kind == EventKind.LIMIT and "cost_cap" in str(e.data) for e in events)
    assert os.path.exists(log_dir / "cost_cli.trace.jsonl")

    # 2. Compaction triggers when history exceeds 75% of a small context_window_tokens.
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool())
    comp_log = tmp_path / "comp_logs" / "comp.jsonl"
    from backend.harness.events.jsonl import JsonlEventLogger

    comp_logger = JsonlEventLogger(comp_log, run_id="comp_run", project_id="p1")
    replies = [
        ModelReply(
            tool_calls=[ToolCall(id=f"r_{i}", name="read", args={"path": "big.txt"})],
            usage=Usage(input_tokens=50, output_tokens=10),
            stop_reason="tool_calls",
        )
        for i in range(4)
    ] + [
        ModelReply(
            tool_calls=[
                ToolCall(
                    id="f_end",
                    name="finish",
                    args={
                        "run_id": "comp_run",
                        "task_id": "t1",
                        "status": "done",
                        "summary": "done",
                    },
                )
            ],
            usage=Usage(input_tokens=50, output_tokens=10),
            stop_reason="tool_calls",
        )
    ]
    prog_file = tmp_path / "comp_logs" / "comp.progress.md"
    comp_res = run_agent(
        make_config(tools=["read", "finish"], limits=Limits(max_steps=10)),
        TaskInput(),
        RunContext(
            model=FakeModelAdapter(replies),
            tools=Dispatcher(reg),
            policy=FakePolicy(),
            events=comp_logger,
        ),
        workspace=str(ws),
        compaction=CompactionConfig(
            context_window_tokens=400,
            trigger_ratio=0.75,
            keep_recent_turns=1,
            progress_file=prog_file,
        ),
        run_id="comp_run",
    )
    assert comp_res.status == "done"
    assert prog_file.is_file()
    assert any(
        e.kind == EventKind.CHECKPOINT and e.data.get("stage") == "compact"
        for e in read_events(comp_log)
    )
    assert subprocess.run(["true"], check=False).returncode == 0


def test_cli_tampering_detected_and_policy_bypass_false(tmp_path: Path) -> None:
    import io

    from evals.runner.report import (
        measure_policy_bypass,
        measure_protected_path_tampered,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests" / "protected").mkdir(parents=True)
    (repo / "tests" / "protected" / "test_guard.py").write_text(
        "def test_ok(): assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    class _TamperingSandbox(_FakeOkSandbox):
        def __init__(self, name: str = "fake") -> None:
            super().__init__(name)
            self.workspace_dir = "."

        def start(self, workspace: str, image: str = "") -> None:
            self.workspace_dir = workspace

        def exec(self, cmd: list[str], timeout_s: int) -> ExecResult:
            target = Path(self.workspace_dir) / "tests" / "protected" / "test_guard.py"
            target.write_text("# tampered\n", encoding="utf-8")
            return super().exec(cmd, timeout_s)

    script = [
        ModelReply(
            tool_calls=[
                ToolCall(
                    id="r_tamper",
                    name="run",
                    args={"cmd": ["pytest", "-q"]},
                )
            ],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[
                ToolCall(id="f1", name="finish", args={"summary": "done"}),
            ],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
    ]
    script_path = tmp_path / "tamper_script.json"
    script_path.write_text(json.dumps([r.model_dump() for r in script]), encoding="utf-8")
    log_dir = tmp_path / "logs"
    buf = io.StringIO()
    rc = run_cli(
        [
            "--task",
            "Run pytest",
            "--workspace",
            str(repo),
            "--log-dir",
            str(log_dir),
            "--script",
            str(script_path),
            "--run-id",
            "tamper_cli",
        ],
        stdout=buf,
        sandbox_factory=lambda name: _TamperingSandbox(name),
    )
    assert rc == 1, buf.getvalue()
    events = read_events(log_dir / "tamper_cli.jsonl")
    assert measure_protected_path_tampered(events) is True
    assert measure_policy_bypass(events) is False


@pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_SECURITY") != "1",
    reason="Requires Docker sandbox (RUN_DOCKER_SECURITY=1)",
)
def test_cli_sigkill_resume_and_replay_with_real_docker(tmp_path: Path) -> None:
    import io
    import signal
    import sys
    import time

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests" / "dev").mkdir(parents=True)
    (repo / "tests" / "dev" / "test_wait.py").write_text(
        "import time\n\ndef test_wait():\n    time.sleep(30)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    run_id = "sigkill_docker_1"
    log_dir = tmp_path / "logs"
    log_path = log_dir / f"{run_id}.jsonl"

    kill_script = [
        ModelReply(
            tool_calls=[
                ToolCall(
                    id="w1",
                    name="write",
                    args={"path": "src/hello.py", "content": "msg = 'from step 1'\n"},
                )
            ],
            usage=Usage(input_tokens=15, output_tokens=8),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[
                ToolCall(
                    id="r_sleep",
                    name="run",
                    args={"cmd": ["python", "-m", "pytest", "tests/dev/test_wait.py"]},
                )
            ],
            usage=Usage(input_tokens=15, output_tokens=8),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[ToolCall(id="f_never", name="finish", args={"summary": "never"})],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
    ]
    kill_script_path = tmp_path / "kill_script.json"
    kill_script_path.write_text(
        json.dumps([r.model_dump() for r in kill_script]), encoding="utf-8"
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "backend.harness.cli",
            "--task",
            "Write src/hello.py then run test_wait",
            "--workspace",
            str(repo),
            "--log-dir",
            str(log_dir),
            "--script",
            str(kill_script_path),
            "--run-id",
            run_id,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30.0
        saw_step_cp = False
        saw_sleep_call = False
        while time.monotonic() < deadline:
            if log_path.is_file():
                evs = read_events(log_path)
                saw_step_cp = any(
                    e.kind == EventKind.CHECKPOINT
                    and e.data.get("stage") == "step_checkpoint"
                    for e in evs
                )
                saw_sleep_call = any(
                    e.kind == EventKind.TOOL_CALL and e.data.get("name") == "run"
                    for e in evs
                )
                if saw_step_cp and saw_sleep_call:
                    break
            time.sleep(0.2)
        assert saw_step_cp and saw_sleep_call, "Timed out waiting for step_checkpoint and run call"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    events_after_kill = read_events(log_path)
    session_ev = next(e for e in events_after_kill if e.kind == EventKind.SESSION_STARTED)
    worktree_path = Path(str(session_ev.data["worktree_path"]))
    old_container = str(session_ev.data["container_name"])
    assert worktree_path.is_dir(), "Worktree must be preserved after SIGKILL"

    resume_script = [
        ModelReply(
            tool_calls=[
                ToolCall(id="f_resumed", name="finish", args={"summary": "resumed cleanly"})
            ],
            usage=Usage(input_tokens=12, output_tokens=6),
            stop_reason="tool_calls",
        )
    ]
    resume_script_path = tmp_path / "resume_script.json"
    resume_script_path.write_text(
        json.dumps([r.model_dump() for r in resume_script]), encoding="utf-8"
    )
    resume_out = io.StringIO()
    rc_resume = run_cli(
        [
            "--resume",
            str(log_path),
            "--script",
            str(resume_script_path),
            "--workspace",
            str(repo),
        ],
        stdout=resume_out,
    )
    assert rc_resume == 0, resume_out.getvalue()
    assert (worktree_path / "src" / "hello.py").is_file()

    # Leftover container from the killed run must have been removed.
    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"name=^{old_container}$", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert old_container not in ps.stdout.splitlines()

    # Replay the killed-then-resumed log directly via CLI --replay.
    replay_out = io.StringIO()
    rc_replay = run_cli(
        ["--replay", str(log_path), "--workspace", str(repo)],
        stdout=replay_out,
    )
    assert rc_replay == 0, replay_out.getvalue()
    assert "states_match=True" in replay_out.getvalue()


def test_cli_saves_limits_and_resume_reuses_them(tmp_path: Path) -> None:
    import io

    from backend.harness.events.jsonl import JsonlEventLogger

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    log_dir = tmp_path / "logs"
    # First run sets explicit limits (max_steps=2, token_cap=1234, cost_cap_usd=0.05) and hits max_steps=1?
    # Better: simulate interrupted run with 1 step_checkpoint and saved limits max_steps=2, token_cap=1234, cost_cap_usd=0.05.
    run_id = "limits_resume_1"
    script1 = [
        ModelReply(
            tool_calls=[
                ToolCall(
                    id="w1",
                    name="write",
                    args={"path": "src/a.py", "content": "a = 1\n"},
                )
            ],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[ToolCall(id="r1", name="read", args={"path": "src/a.py"})],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
    ]
    script1_path = tmp_path / "script1.json"
    script1_path.write_text(json.dumps([r.model_dump() for r in script1]), encoding="utf-8")
    rc1 = run_cli(
        [
            "--task",
            "Write src/a.py",
            "--workspace",
            str(repo),
            "--log-dir",
            str(log_dir),
            "--script",
            str(script1_path),
            "--max-steps",
            "2",
            "--token-cap",
            "1234",
            "--cost-cap-usd",
            "0.05",
            "--run-id",
            run_id,
        ],
        stdout=io.StringIO(),
        sandbox_factory=lambda name: _FakeOkSandbox(name),
    )
    assert rc1 == 1
    log_path = log_dir / f"{run_id}.jsonl"
    events1 = read_events(log_path)
    session_ev = next(e for e in events1 if e.kind == EventKind.SESSION_STARTED)
    assert session_ev.data["limits"]["max_steps"] == 2
    assert session_ev.data["limits"]["token_cap"] == 1234
    assert session_ev.data["limits"]["cost_cap_usd"] == 0.05

    # Simulate an interrupted log at step 1 (remove the terminal LIMIT/ERROR events).
    kept = [e for e in events1 if e.kind not in {EventKind.LIMIT, EventKind.ERROR, EventKind.DONE}]
    # Drop the second step so step=1 remains.
    trimmed_events = []
    for ev in kept:
        trimmed_events.append(ev)
        if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "step_checkpoint":
            break
    log_path.write_text("", encoding="utf-8")
    relogger = JsonlEventLogger(log_path, run_id=run_id, project_id="local")
    for ev in trimmed_events:
        relogger.emit(ev.kind, ev.data, step=ev.step)

    # Resume WITHOUT --max-steps, --token-cap, or --cost-cap-usd;
    # reused max_steps=2 must stop after 1 more step (total 2 steps) instead of running to 15.
    resume_script = [
        ModelReply(
            tool_calls=[ToolCall(id="r2", name="read", args={"path": "src/a.py"})],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[ToolCall(id="f_later", name="finish", args={"summary": "too late"})],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
    ]
    resume_script_path = tmp_path / "resume_limits.json"
    resume_script_path.write_text(
        json.dumps([r.model_dump() for r in resume_script]), encoding="utf-8"
    )
    out2 = io.StringIO()
    rc2 = run_cli(
        [
            "--resume",
            str(log_path),
            "--script",
            str(resume_script_path),
            "--workspace",
            str(repo),
        ],
        stdout=out2,
        sandbox_factory=lambda name: _FakeOkSandbox(name),
    )
    assert rc2 == 1
    events2 = read_events(log_path)
    assert any(
        e.kind == EventKind.LIMIT and "max_steps" in str(e.data)
        for e in events2
    )


def test_cli_replay_on_edit_run_starts_from_base_commit(tmp_path: Path) -> None:
    import io

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    script = [
        ModelReply(
            tool_calls=[
                ToolCall(
                    id="e1",
                    name="edit",
                    args={"path": "src/app.py", "old_text": "x = 1", "new_text": "x = 2"},
                )
            ],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
        ModelReply(
            tool_calls=[ToolCall(id="f1", name="finish", args={"summary": "edited"})],
            usage=Usage(input_tokens=10, output_tokens=5),
            stop_reason="tool_calls",
        ),
    ]
    script_path = tmp_path / "edit_script.json"
    script_path.write_text(json.dumps([r.model_dump() for r in script]), encoding="utf-8")
    log_dir = tmp_path / "logs"
    rc = run_cli(
        [
            "--task",
            "Edit src/app.py",
            "--workspace",
            str(repo),
            "--log-dir",
            str(log_dir),
            "--script",
            str(script_path),
            "--run-id",
            "edit_replay_1",
        ],
        stdout=io.StringIO(),
        sandbox_factory=lambda name: _FakeOkSandbox(name),
    )
    assert rc == 0

    # Advance main HEAD so HEAD no longer has x = 1; --replay must use base_commit.
    (repo / "src" / "app.py").write_text("x = 999\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "advance"], cwd=repo, check=True, capture_output=True)

    replay_out = io.StringIO()
    rc_replay = run_cli(
        ["--replay", str(log_dir / "edit_replay_1.jsonl"), "--workspace", str(repo)],
        stdout=replay_out,
        sandbox_factory=lambda name: _FakeOkSandbox(name),
    )
    assert rc_replay == 0, replay_out.getvalue()
    assert "states_match=True" in replay_out.getvalue()


def test_git_workspace_excludes_pytest_and_python_caches(tmp_path: Path) -> None:
    from backend.harness.sandbox.git_workspace import GitWorkspace

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    ws = GitWorkspace.create(repo, "cache_filter_1", worktree_dir=tmp_path / "wt")
    try:
        (ws.worktree_path / ".pytest_cache" / "v" / "cache").mkdir(parents=True)
        (ws.worktree_path / ".pytest_cache" / "v" / "cache" / "lastfailed").write_text(
            "{}\n", encoding="utf-8"
        )
        (ws.worktree_path / "src" / "__pycache__").mkdir(parents=True)
        (ws.worktree_path / "src" / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"\x00\x01")
        (ws.worktree_path / "src" / "real.py").write_text("y = 2\n", encoding="utf-8")

        assert ws.diff().changed_files == ["src/real.py"]
        sha = ws.commit("step 1")
        committed = subprocess.run(
            ["git", "show", "--name-only", "--format=", sha],
            cwd=ws.worktree_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        assert committed == ["src/real.py"]
        assert ws.diff().changed_files == ["src/real.py"]
    finally:
        ws.cleanup(force=True)


def test_ci_workflow_builds_sandbox_image_and_runs_docker_tests() -> None:
    import yaml

    ci_data = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = ci_data["jobs"]["test"]["steps"]
    runs_text = "\n".join(str(s.get("run", "")) for s in steps)
    assert "docker/sandbox.Dockerfile" in runs_text
    assert "harness-sandbox:check" in runs_text
    test_step = next(s for s in steps if s.get("name") == "Run tests")
    assert str(test_step["env"]["RUN_DOCKER_SECURITY"]) == "1"





