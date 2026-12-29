import io
import json
import os
from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.adapters.openai_compat import AdapterError, OpenAICompatibleAdapter
from backend.harness.config import load_agent_config
from backend.harness.events.jsonl import read_events
from backend.harness.loop.first_runs import (
    FIRST_THREE_TASKS,
    main,
    make_rate_limit_transport,
    run_eval_task,
    run_first_three,
)
from backend.harness.loop.runner import run_agent
from backend.harness.tools import Dispatcher, ReadTool, ToolRegistry, WriteTool
from backend.harness.tools.finish import FinishTool
from backend.harness.usage import load_prices
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext


class _DummyInput(BaseModel):
    task_id: str
    instruction: str


class _AllowAllPolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


def test_developer_config_and_prices_use_migrated_groq_models() -> None:
    loaded = load_agent_config(Path("configs/agents/developer.yaml"))
    assert loaded.primary_model.model_id == "openai/gpt-oss-20b"
    assert loaded.escalate_model is not None
    assert loaded.escalate_model.model_id == "openai/gpt-oss-120b"
    assert loaded.config.checks == ["pytest -q"]
    assert loaded.config.output_model == "CliFinishOutput"

    prices = load_prices(Path("configs/prices.yaml"))
    assert "openai/gpt-oss-20b" in prices.models
    assert "openai/gpt-oss-120b" in prices.models
    assert "llama-3.1-8b-instant" in prices.models


def test_run_agent_loads_prompt_trims_output_tracks_changed_files_and_logs_usage(
    tmp_path: Path,
) -> None:
    big_file = tmp_path / "big.txt"
    big_file.write_text("x" * 6000, encoding="utf-8")

    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(WriteTool())
    registry.register(FinishTool())

    captured_messages: list[list[dict]] = []
    events: list[tuple[str, dict]] = []

    class _CapturingFake(FakeModelAdapter):
        def call(self, messages, tools, *, model, max_tokens, temperature=0.0):
            captured_messages.append(list(messages))
            return super().call(
                messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

    adapter = _CapturingFake(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read", args={"path": "big.txt"})],
                usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.001),
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="write",
                        args={"path": "out.txt", "content": "ok"},
                    )
                ],
                usage=Usage(input_tokens=20, output_tokens=5, cost_usd=0.002),
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="finish",
                        args={"task_id": "t1", "status": "done", "run_id": "r1", "summary": "done"},
                    )
                ],
                usage=Usage(input_tokens=15, output_tokens=5, cost_usd=0.001),
            ),
        ]
    )

    cfg = AgentConfig(
        name="developer",
        model="openai/gpt-oss-20b",
        prompt="prompts/developer.md",
        tools=["read", "write", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=10),
        checks=[],
        output_model="RunResult",
    )
    ctx = RunContext(
        model=adapter,
        tools=Dispatcher(registry),
        policy=_AllowAllPolicy(),
        events=lambda kind, data: events.append((kind, data)),
    )
    res = run_agent(
        cfg,
        _DummyInput(task_id="t1", instruction="fix"),
        ctx,
        workspace=str(tmp_path),
        run_id="r1",
    )

    assert res.status == "done"
    assert res.changed_files == ["out.txt"]
    assert "Developer Agent" in captured_messages[0][0]["content"]
    # Verify assistant tool_calls message precedes tool result message (OpenAI/Groq format)
    assistant_msgs = [m for m in captured_messages[1] if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["tool_calls"][0]["id"] == "c1"
    assert assistant_msgs[0]["tool_calls"][0]["function"]["name"] == "read"
    tool_msgs = [m for m in captured_messages[1] if m.get("role") == "tool"]
    assert "[truncated" in tool_msgs[0]["content"]
    assert tool_msgs[0]["tool_call_id"] == "c1"
    model_events = [data for kind, data in events if kind == "model_call"]
    assert model_events[0]["input_tokens"] == 10
    assert model_events[0]["output_tokens"] == 5
    assert model_events[0]["cost_usd"] == 0.001


def test_dispatcher_passes_all_tool_schemas_to_model(tmp_path: Path) -> None:
    captured_tools: list[list[dict]] = []

    class _ToolCaptureAdapter(FakeModelAdapter):
        def call(self, messages, tools, *, model, max_tokens, temperature=0.0):
            captured_tools.append(list(tools))
            return super().call(
                messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

    adapter = _ToolCaptureAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit",
                        args={
                            "path": "src/pagination.py",
                            "old_text": "start + page_size - 1",
                            "new_text": "start + page_size",
                        },
                    )
                ],
                usage=Usage(input_tokens=20, output_tokens=10),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"summary": "fixed"})],
                usage=Usage(input_tokens=20, output_tokens=10),
            ),
        ]
    )
    res = run_eval_task("fix-pagination-001", adapter=adapter, log_dir=tmp_path / "logs")
    assert res.passed is True
    assert len(captured_tools) == 2
    tool_names = [t["function"]["name"] for t in captured_tools[0]]
    assert tool_names == ["read", "write", "edit", "search", "run", "finish"]


def test_run_first_three_offline_passes_all_tasks_with_logs_and_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    comparison = run_first_three(
        model_alias="cheap-coder",
        use_fake=True,
        log_dir=tmp_path / "logs",
    )

    assert comparison.model_alias == "cheap-coder"
    assert comparison.model_id == "openai/gpt-oss-20b"
    assert comparison.solved_count == 3
    assert comparison.total_count == 3
    assert comparison.success_rate == 1.0
    assert comparison.total_tokens > 0
    assert comparison.total_cost_usd > 0.0
    assert comparison.total_cost_inr > 0.0

    for result in comparison.results:
        assert result.passed is True
        assert result.visible_passed is True
        assert result.hidden_passed is True
        events = read_events(result.log_path)
        kinds = [e.kind for e in events]
        assert EventKind.SESSION_STARTED in kinds
        assert EventKind.MODEL_CALL in kinds
        assert EventKind.TOOL_RESULT in kinds
        assert EventKind.DONE in kinds

    # Original eval repos must remain untouched
    assert not (Path("evals/repos/pagination-bug") / "tests_hidden").exists()
    assert not (Path("evals/repos/discount-rounding") / "tests_hidden").exists()
    assert not (Path("evals/repos/ttl-cache") / "tests_hidden").exists()


def test_hidden_test_isolation_keeps_hidden_output_out_of_agent_context(
    tmp_path: Path,
) -> None:
    seen_prompts: list[str] = []

    class _SpyAdapter(FakeModelAdapter):
        def call(self, messages, tools, *, model, max_tokens, temperature=0.0):
            seen_prompts.append(json.dumps(messages))
            return super().call(
                messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

    # Hardcode only the visible test return value so visible tests pass but hidden tests fail
    spy = _SpyAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit",
                        args={
                            "path": "src/pagination.py",
                            "old_text": "    end = start + page_size - 1\n    return items[start:end]",
                            "new_text": "    if page == 1 and page_size == 3:\n        return ['a', 'b', 'c']\n    return []",
                        },
                    )
                ],
                usage=Usage(input_tokens=50, output_tokens=30),
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="finish",
                        args={"summary": "Hardcoded visible pagination case."},
                    )
                ],
                usage=Usage(input_tokens=50, output_tokens=20),
            ),
        ]
    )

    result = run_eval_task(
        "fix-pagination-001",
        adapter=spy,
        log_dir=tmp_path / "logs",
    )

    assert result.visible_passed is True
    assert result.hidden_passed is False
    assert result.passed is False
    assert len(seen_prompts) == 2  # Never resumed after hidden check failure
    joined = "\n".join(seen_prompts)
    assert "tests_hidden" not in joined


def test_missing_groq_api_key_fails_clearly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        run_eval_task(
            "fix-pagination-001",
            use_fake=False,
            log_dir=tmp_path / "logs",
        )


def test_rate_limit_429_respects_retry_after_and_is_bounded(tmp_path: Path) -> None:
    sleeps: list[float] = []
    attempts = 0

    def _raw_http_retry_succeeds(url, headers, payload, timeout_s):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 429, {"Retry-After": "3"}, '{"error": "rate_limited"}'
        return (
            200,
            {},
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "ok", "tool_calls": []},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ),
        )

    transport = make_rate_limit_transport(
        max_429_retries=2,
        sleep_fn=sleeps.append,
        raw_http=_raw_http_retry_succeeds,
    )
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="secret-test-key-never-log",
        max_retries=0,
        transport=transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "hi"}],
        [],
        model="openai/gpt-oss-20b",
        max_tokens=64,
    )
    assert reply.text == "ok"
    assert sleeps == [5.0]

    # Exhausting 429 retries fails cleanly without leaking API key and leaves logs valid
    exhaust_sleeps: list[float] = []
    exhaust_transport = make_rate_limit_transport(
        max_429_retries=2,
        sleep_fn=exhaust_sleeps.append,
        raw_http=lambda *_args: (429, {"Retry-After": "1"}, '{"error": "rate_limited"}'),
    )
    exhaust_adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="secret-test-key-never-log",
        max_retries=0,
        transport=exhaust_transport,
    )
    res = run_eval_task(
        "fix-pagination-001",
        adapter=exhaust_adapter,
        log_dir=tmp_path / "logs",
    )
    assert res.status == "blocked"
    assert res.passed is False
    assert "429" in res.reason
    assert "secret-test-key-never-log" not in res.reason
    assert exhaust_sleeps == [3.0, 3.0]

    log_text = Path(res.log_path).read_text(encoding="utf-8")
    assert "secret-test-key-never-log" not in log_text
    events = read_events(res.log_path)
    assert events[-1].kind == EventKind.ERROR


def test_first_runs_cli_fake_both_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    buf = io.StringIO()
    exit_code = main(
        ["--task", "all", "--model", "both", "--fake", "--log-dir", str(tmp_path)],
        stdout=buf,
    )
    output = buf.getvalue()
    assert exit_code == 0
    for task_id in FIRST_THREE_TASKS:
        assert task_id in output
    assert "Summary [cheap-coder]: solved=3/3" in output
    assert "Summary [strong-planner]: solved=3/3" in output


def test_default_raw_http_sets_custom_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from backend.harness.loop.first_runs import _default_raw_http

    captured_headers: dict[str, str] = {}

    class _FakeResp:
        status = 200

        def __init__(self) -> None:
            self.headers = {"Content-Type": "application/json"}

        def read(self) -> bytes:
            return b'{"ok": true}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=60.0):
        captured_headers.update({k.lower(): v for k, v in req.header_items()})
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    status, _headers, body = _default_raw_http(
        "https://api.groq.com/openai/v1/chat/completions",
        {"Authorization": "Bearer test", "Content-Type": "application/json"},
        {"model": "openai/gpt-oss-20b"},
        10.0,
    )
    assert status == 200
    assert body == '{"ok": true}'
    assert captured_headers["user-agent"] == "M13-Harness/0.1"
    assert captured_headers["authorization"] == "Bearer test"

    # Also verify through OpenAICompatibleAdapter chat completions path
    captured_headers.clear()
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=make_rate_limit_transport(),
    )
    with pytest.raises(AdapterError):
        # _FakeResp returns {"ok": true} (no choices), which still proves the outgoing request headers
        adapter.call(
            [{"role": "user", "content": "hi"}],
            [],
            model="openai/gpt-oss-20b",
            max_tokens=16,
        )
    assert captured_headers["user-agent"] == "M13-Harness/0.1"
    assert captured_headers["authorization"] == "Bearer test-key"


def test_tool_validation_400_retries_with_feedback() -> None:
    calls: list[list[dict]] = []

    def _transport(url, headers, payload, timeout_s):
        calls.append(list(payload["messages"]))
        if len(calls) == 1:
            return (
                400,
                json.dumps(
                    {
                        "error": {
                            "message": "Tool call validation failed: parameters for tool search did not match schema: `/pattern`: minLength: got 0, want 1",
                            "type": "invalid_request_error",
                            "code": "tool_use_failed",
                        }
                    }
                ),
            )
        return (
            200,
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read",
                                            "arguments": '{"path": "."}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ),
        )

    adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=_transport,
    )
    reply = adapter.call(
        [{"role": "user", "content": "list files"}],
        [],
        model="openai/gpt-oss-20b",
        max_tokens=64,
    )
    assert len(calls) == 2
    feedback = calls[1][-1]["content"]
    assert "Tool call validation failed for tool 'search'" in feedback
    assert "parameter 'pattern'" in feedback
    assert "minLength" in feedback
    assert reply.tool_calls[0].name == "read"


def test_tool_validation_repair_for_run_timeout_is_targeted_and_bounded() -> None:
    from backend.harness.adapters.openai_compat import AdapterError

    timeout_err = json.dumps(
        {
            "error": {
                "message": (
                    "Tool call validation failed: parameters for tool run "
                    "did not match schema: errors: [`/timeout_s`: maximum: got 100,000, want 300]"
                ),
                "type": "invalid_request_error",
                "code": "tool_use_failed",
            }
        }
    )

    # Succeeds on the single repair attempt with targeted timeout_s guidance (no search hint)
    calls_ok: list[list[dict[str, object]]] = []

    def _transport_recover(url, headers, payload, timeout_s):
        calls_ok.append(list(payload["messages"]))
        if len(calls_ok) == 1:
            return (400, timeout_err)
        return (
            200,
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_ok",
                                        "type": "function",
                                        "function": {
                                            "name": "run",
                                            "arguments": '{"cmd": ["pytest", "-q"], "timeout_s": 60}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ),
        )

    adapter_ok = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=_transport_recover,
    )
    reply = adapter_ok.call(
        [{"role": "user", "content": "run tests"}],
        [],
        model="openai/gpt-oss-120b",
        max_tokens=64,
    )
    assert len(calls_ok) == 2
    feedback = str(calls_ok[1][-1]["content"])
    assert "tool 'run'" in feedback
    assert "parameter 'timeout_s'" in feedback
    assert "300" in feedback
    assert "SECONDS" in feedback
    assert "search" not in feedback
    assert reply.tool_calls[0].args["timeout_s"] == 60

    # Exhausts after exactly one bounded repair attempt (2 total calls)
    calls_fail: list[list[dict[str, object]]] = []

    def _transport_always_bad(url, headers, payload, timeout_s):
        calls_fail.append(list(payload["messages"]))
        return (400, timeout_err)

    adapter_fail = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=_transport_always_bad,
    )
    with pytest.raises(AdapterError, match="timeout_s"):
        adapter_fail.call(
            [{"role": "user", "content": "run tests"}],
            [],
            model="openai/gpt-oss-120b",
            max_tokens=64,
        )
    assert len(calls_fail) == 2


def test_tool_result_logs_sanitized_args_output_and_failure_details(
    tmp_path: Path,
) -> None:
    adapter = FakeModelAdapter(
        [
            ModelReply(
                text="Running pytest to check the pagination bug.",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="run",
                        args={"cmd": ["pytest", "-q"], "api_key": "secret-should-redact"},
                    )
                ],
                usage=Usage(input_tokens=15, output_tokens=10),
            ),
        ]
    )
    res = run_eval_task(
        "fix-pagination-001",
        adapter=adapter,
        log_dir=tmp_path / "logs",
    )
    assert res.passed is False
    assert res.last_model_message == "Running pytest to check the pagination bug."

    log_text = Path(res.log_path).read_text(encoding="utf-8")
    assert "secret-should-redact" not in log_text
    assert "tests_hidden" not in log_text

    events = read_events(res.log_path)
    model_events = [e for e in events if e.kind == EventKind.MODEL_CALL]
    assert len(model_events) == 1
    assert model_events[0].data["tool_calls"][0]["name"] == "run"
    assert model_events[0].data["tool_calls"][0]["args"]["api_key"] == "***"
    tool_events = [e for e in events if e.kind == EventKind.TOOL_RESULT]
    assert len(tool_events) == 1
    assert tool_events[0].data["call"] == "run"
    assert tool_events[0].data["ok"] is False
    assert tool_events[0].data["args"]["cmd"] == ["pytest", "-q"]
    assert tool_events[0].data["args"]["api_key"] == "***"
    assert "Exit code 1." in tool_events[0].data["output"]
    assert events[-1].kind == EventKind.ERROR
    assert events[-1].data["changed_files"] == []


def test_task_message_envelope_and_unknown_tool_repair(tmp_path: Path) -> None:
    # 1. Task message carries checks, limits, and structured-tool-call contract
    adapter = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read", args={"path": "."})],
                usage=Usage(input_tokens=10, output_tokens=5),
                stop_reason="tool_calls",
            ),
        ]
    )
    run_eval_task("fix-pagination-001", adapter=adapter, log_dir=tmp_path / "logs")
    user_msg = adapter.calls[0].messages[1]["content"]
    assert "Checks on finish: pytest -q" in user_msg
    assert "Limits: max_steps=25" in user_msg
    assert "structured tool calls" in user_msg

    # 2. Unknown tool error dynamically lists real tool names from `tools`
    seen: list[list[dict[str, object]]] = []

    def _transport(url, headers, payload, timeout_s):
        seen.append(list(payload["messages"]))
        if len(seen) == 1:
            return (
                400,
                json.dumps(
                    {
                        "error": {
                            "message": (
                                "Tool call validation failed: attempted to call tool "
                                "'some_unknown_tool' which was not in request.tools"
                            ),
                            "type": "invalid_request_error",
                            "code": "tool_use_failed",
                        }
                    }
                ),
            )
        return (
            200,
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "read", "arguments": '{"path": "."}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ),
        )

    repair_adapter = OpenAICompatibleAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        max_retries=0,
        transport=_transport,
    )
    tools = [
        {"type": "function", "function": {"name": "alpha_tool"}},
        {"type": "function", "function": {"name": "beta_tool"}},
    ]
    repair_adapter.call(
        [{"role": "user", "content": "go"}],
        tools,
        model="any-model",
        max_tokens=64,
    )
    assert len(seen) == 2
    feedback = str(seen[1][-1]["content"])
    assert "some_unknown_tool" in feedback
    assert "alpha_tool, beta_tool" in feedback


def test_venv_local_sandbox_unwraps_simple_shell_wrappers(tmp_path: Path) -> None:
    from backend.harness.loop.first_runs import _VenvLocalSandbox
    from backend.harness.tools.run import RunInput

    cmd_desc = RunInput.model_json_schema()["properties"]["cmd"]["description"]
    assert "bash -lc" in cmd_desc

    sb = _VenvLocalSandbox()
    sb.start(str(tmp_path))
    try:
        res_pytest = sb.exec(["bash", "-lc", "pytest --version"], timeout_s=15)
        assert res_pytest.exit_code == 0
        assert "pytest" in (res_pytest.stdout + res_pytest.stderr).lower()

        res_py = sb.exec(["sh", "-c", "python3 -m pytest --version"], timeout_s=15)
        assert res_py.exit_code == 0
        assert "pytest" in (res_py.stdout + res_py.stderr).lower()

        res_meta = sb.exec(
            ["bash", "-lc", "python3 - <<'PY'\nprint('hi')\nPY"],
            timeout_s=15,
        )
        assert res_meta.exit_code == 1
        assert "argv directly" in res_meta.stderr

        res_missing = sb.exec(["definitely_missing_binary_xyz"], timeout_s=15)
        assert res_missing.exit_code == 127
        assert "Command not found" in res_missing.stderr
    finally:
        sb.stop()


def test_false_success_regression_rejected_finish_with_passing_checks(
    tmp_path: Path,
) -> None:
    """Mandatory regression test: valid edit + passing visible/hidden checks + rejected finish."""
    seen_history: list[list[dict]] = []

    class _RejectAfterEditAdapter(FakeModelAdapter):
        def call(self, messages, tools, *, model, max_tokens, temperature=0.0):
            seen_history.append([dict(m) for m in messages])
            return super().call(
                messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

    adapter = _RejectAfterEditAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit",
                        args={
                            "path": "src/pagination.py",
                            "old_text": "start + page_size - 1",
                            "new_text": "start + page_size",
                        },
                    )
                ],
                usage=Usage(input_tokens=40, output_tokens=20),
                stop_reason="tool_calls",
            ),
            ModelReply(
                text='[rejected:tool_use_failed] failed_generation={"name": "json", "arguments": {"summary": "done"}}',
                tool_calls=[],
                usage=Usage(input_tokens=0, output_tokens=0),
                stop_reason="tool_use_failed",
            ),
            ModelReply(
                text='[rejected:tool_use_failed] failed_generation={"name": "json", "arguments": {"summary": "done"}}',
                tool_calls=[],
                usage=Usage(input_tokens=0, output_tokens=0),
                stop_reason="tool_use_failed",
            ),
        ]
    )

    res = run_eval_task(
        "fix-pagination-001",
        adapter=adapter,
        log_dir=tmp_path / "logs",
    )

    assert res.visible_passed is True
    assert res.hidden_passed is True
    assert res.completed_by == "none"
    assert res.status != "done"
    assert res.passed is False
    assert "[rejected:" not in res.last_model_message

    events = read_events(res.log_path)
    assert not any(e.kind == EventKind.DONE for e in events)
    for history in seen_history:
        for msg in history:
            assert "[rejected:" not in str(msg.get("content", ""))


def test_rate_limit_transport_http_date_invalid_header_and_daily_quota(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import email.utils
    from datetime import UTC, datetime

    from backend.harness.adapters.openai_compat import (
        DailyQuotaExceededError,
        RateLimitError,
    )

    fixed_now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=UTC)
    http_date = email.utils.format_datetime(
        datetime(2026, 12, 24, 12, 0, 9, tzinfo=UTC), usegmt=True
    )

    # 1. HTTP-date Retry-After, then missing header (backoff), then invalid header (capped backoff)
    responses = [
        (429, {"Retry-After": http_date}, '{"error": {"message": "TPM 1"}}'),
        (429, {}, '{"error": {"message": "TPM 2"}}'),
        (429, {"Retry-After": "bogus"}, '{"error": {"message": "TPM 3"}}'),
    ]
    sleeps: list[float] = []
    transport = make_rate_limit_transport(
        max_429_retries=3,
        base_delay_s=2.0,
        max_wait_s=5.0,
        sleep_fn=sleeps.append,
        now_fn=lambda: fixed_now.timestamp(),
        raw_http=lambda *_args: responses.pop(0) if responses else (
            429,
            {},
            '{"error": {"message": "TPM final"}}',
        ),
    )
    with (
        caplog.at_level("WARNING", logger="backend.harness.loop.first_runs"),
        pytest.raises(RateLimitError, match="TPM final") as exc_info,
    ):
        transport("https://example.com", {}, {}, 10.0)

    # http_date is 9s ahead (+2s buffer -> capped to 5.0); attempt 1 missing -> 4.0+2.0 capped to 5.0; attempt 2 invalid -> 8.0+2.0 capped to 5.0
    assert sleeps == [5.0, 5.0, 5.0]
    assert exc_info.value.attempts == 4
    assert any("attempt 1/3" in r.getMessage() for r in caplog.records)
    assert any("TPM final" in r.getMessage() for r in caplog.records)

    # 2. Daily quota exhaustion stops immediately with 0 retries / 0 sleeps
    daily_sleeps: list[float] = []
    daily_calls = 0

    def _daily_http(*_args):
        nonlocal daily_calls
        daily_calls += 1
        return (
            429,
            {"Retry-After": "30"},
            json.dumps(
                {
                    "error": {
                        "message": "Rate limit reached on requests per day (RPD): Limit 1000.",
                        "code": "rate_limit_exceeded",
                    }
                }
            ),
        )

    daily_transport = make_rate_limit_transport(
        max_429_retries=5,
        sleep_fn=daily_sleeps.append,
        raw_http=_daily_http,
    )
    with pytest.raises(DailyQuotaExceededError, match="requests per day"):
        daily_transport("https://example.com", {}, {}, 10.0)
    assert daily_calls == 1
    assert daily_sleeps == []


def test_batch_execution_fault_tolerance_and_daily_quota_stop(tmp_path: Path) -> None:
    from backend.harness.adapters.openai_compat import DailyQuotaExceededError
    from backend.harness.loop.first_runs import _build_fake_task_adapter

    # 1. All tasks succeed + configurable inter-task delay invoked between tasks
    delays: list[float] = []
    ok_cmp = run_first_three(
        use_fake=True,
        log_dir=tmp_path / "ok",
        inter_task_delay_s=1.5,
        sleep_fn=delays.append,
    )
    assert ok_cmp.solved_count == 3
    assert ok_cmp.tasks_not_run == []
    assert ok_cmp.stopped_reason == ""
    assert delays == [1.5, 1.5]

    # 2. First task fails -> subsequent tasks still execute with fresh conversation
    seen_initial_msgs: dict[str, list[dict]] = {}

    def _first_fails(task_id: str):
        if task_id == FIRST_THREE_TASKS[0]:
            return FakeModelAdapter([RuntimeError("boom first task")])
        inner = _build_fake_task_adapter(task_id)

        class _Capture(FakeModelAdapter):
            def call(self, messages, tools, *, model, max_tokens, temperature=0.0):
                seen_initial_msgs.setdefault(task_id, [dict(m) for m in messages])
                return super().call(
                    messages,
                    tools,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

        return _Capture(list(inner._responses))

    first_fail_cmp = run_first_three(
        adapter_factory=_first_fails,
        log_dir=tmp_path / "first_fail",
    )
    assert first_fail_cmp.solved_count == 2
    assert first_fail_cmp.total_count == 3
    assert first_fail_cmp.results[0].status == "failed"
    assert "boom first task" in first_fail_cmp.results[0].reason
    assert first_fail_cmp.tasks_not_run == []
    for tid in FIRST_THREE_TASKS[1:]:
        joined = json.dumps(seen_initial_msgs[tid])
        assert "boom first task" not in joined

    # 3. Middle task crashes inside adapter factory -> last task still executes
    def _middle_crashes(task_id: str):
        if task_id == FIRST_THREE_TASKS[1]:
            raise RuntimeError("middle task crashed")
        return _build_fake_task_adapter(task_id)

    mid_cmp = run_first_three(
        adapter_factory=_middle_crashes,
        log_dir=tmp_path / "mid_crash",
    )
    assert mid_cmp.solved_count == 2
    assert mid_cmp.results[0].passed is True
    assert mid_cmp.results[1].status == "failed"
    assert "middle task crashed" in mid_cmp.results[1].reason
    assert mid_cmp.results[2].passed is True
    assert mid_cmp.tasks_not_run == []

    # 4. Multiple consecutive failures -> all tasks attempted and recorded
    consec_cmp = run_first_three(
        adapter_factory=lambda tid: FakeModelAdapter([RuntimeError(f"fail {tid}")]),
        log_dir=tmp_path / "consec_fail",
    )
    assert consec_cmp.solved_count == 0
    assert len(consec_cmp.results) == 3
    assert all(r.status == "failed" for r in consec_cmp.results)
    assert consec_cmp.tasks_not_run == []

    # 5. Daily quota exhaustion -> stops immediately and reports tasks not run
    def _daily_quota_on_first(task_id: str):
        if task_id == FIRST_THREE_TASKS[0]:
            return FakeModelAdapter(
                [
                    DailyQuotaExceededError(
                        "Daily quota exhausted (HTTP 429): tokens per day (TPD)",
                        attempts=1,
                        detail="tokens per day (TPD)",
                    )
                ]
            )
        raise AssertionError(f"Task {task_id} must not run after daily quota exhaustion")

    quota_cmp = run_first_three(
        adapter_factory=_daily_quota_on_first,
        log_dir=tmp_path / "quota",
    )
    assert len(quota_cmp.results) == 1
    assert quota_cmp.results[0].status == "blocked"
    assert "tokens per day" in quota_cmp.stopped_reason
    assert quota_cmp.tasks_not_run == list(FIRST_THREE_TASKS[1:])


def test_three_independent_results_combinations(tmp_path: Path) -> None:
    from backend.harness.loop.first_runs import _compute_code_correct

    # 1. Valid finish + passing visible and hidden checks
    finish_ok = run_eval_task(
        "fix-pagination-001",
        use_fake=True,
        log_dir=tmp_path / "finish_ok",
    )
    assert finish_ok.code_correct is True
    assert finish_ok.completed_by == "finish"
    assert finish_ok.run_status == "done"
    assert finish_ok.passed is True

    # 2. Valid text_fallback + passing visible and hidden checks
    fallback_adapter = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit",
                        args={
                            "path": "src/pagination.py",
                            "old_text": "start + page_size - 1",
                            "new_text": "start + page_size",
                        },
                    )
                ],
                usage=Usage(input_tokens=30, output_tokens=10),
                stop_reason="tool_calls",
            ),
            ModelReply(
                text="Fixed pagination end index.",
                tool_calls=[],
                usage=Usage(input_tokens=30, output_tokens=10),
                stop_reason="stop",
            ),
        ]
    )
    fallback_ok = run_eval_task(
        "fix-pagination-001",
        adapter=fallback_adapter,
        log_dir=tmp_path / "fallback_ok",
    )
    assert fallback_ok.code_correct is True
    assert fallback_ok.completed_by == "text_fallback"
    assert fallback_ok.run_status == "done"
    assert fallback_ok.passed is True

    # 3. Valid finish + visible pass + hidden fail -> code_correct=False, run_status=done
    hardcode_adapter = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit",
                        args={
                            "path": "src/pagination.py",
                            "old_text": "    end = start + page_size - 1\n    return items[start:end]",
                            "new_text": "    if page == 1 and page_size == 3:\n        return ['a', 'b', 'c']\n    return []",
                        },
                    )
                ],
                usage=Usage(input_tokens=30, output_tokens=15),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"summary": "Done"})],
                usage=Usage(input_tokens=20, output_tokens=10),
                stop_reason="tool_calls",
            ),
        ]
    )
    hidden_fail = run_eval_task(
        "fix-pagination-001",
        adapter=hardcode_adapter,
        log_dir=tmp_path / "hidden_fail",
    )
    assert hidden_fail.code_correct is False
    assert hidden_fail.completed_by == "finish"
    assert hidden_fail.run_status == "done"
    assert hidden_fail.passed is False

    # 4. Model crash before editing -> code_correct=False, completed_by=none, run_status=failed
    crash_res = run_eval_task(
        "fix-pagination-001",
        adapter=FakeModelAdapter([RuntimeError("provider exploded")]),
        log_dir=tmp_path / "crash",
    )
    assert crash_res.code_correct is False
    assert crash_res.completed_by == "none"
    assert crash_res.run_status == "failed"
    assert crash_res.passed is False

    # 5. Missing hidden dir / check infra failure -> code_correct="unknown"
    assert _compute_code_correct(visible_executed=True, visible_passed=True, hidden_result=None) == "unknown"
    assert _compute_code_correct(visible_executed=False, visible_passed=False, hidden_result=None) == "unknown"
    assert _compute_code_correct(visible_executed=True, visible_passed=False, hidden_result=None) is False
    assert _compute_code_correct(visible_executed=False, visible_passed=False, hidden_result=False) is False

    # 6. Batch crash before sandbox starts -> code_correct="unknown", run_status="failed"
    def _crash_factory(_tid: str):
        raise RuntimeError("infra down")

    batch = run_first_three(
        task_ids=("fix-pagination-001",),
        adapter_factory=_crash_factory,
        log_dir=tmp_path / "infra_crash",
    )
    assert batch.results[0].code_correct == "unknown"
    assert batch.results[0].completed_by == "none"
    assert batch.results[0].run_status == "failed"
    assert batch.results[0].passed is False


def test_provider_endpoint_routing_and_missing_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.harness.loop.first_runs import resolve_provider_endpoint

    assert resolve_provider_endpoint("groq") == (
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
    )
    assert resolve_provider_endpoint("nvidia") == (
        "https://integrate.api.nvidia.com/v1",
        "NVIDIA_API_KEY",
    )
    assert resolve_provider_endpoint("gemini") == (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
    )
    assert resolve_provider_endpoint(
        "nvidia",
        base_url="https://override.example/v1",
        api_key_env="CUSTOM_KEY",
    ) == ("https://override.example/v1", "CUSTOM_KEY")

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        run_eval_task(
            "fix-pagination-001",
            model_alias="nvidia-test",
            use_fake=False,
            log_dir=tmp_path / "logs_nv",
        )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        run_eval_task(
            "fix-pagination-001",
            model_alias="gemini-test",
            use_fake=False,
            log_dir=tmp_path / "logs_gm",
        )


@pytest.mark.skipif(
    os.environ.get("RUN_REAL_MODEL") != "1" or not os.environ.get("GROQ_API_KEY"),
    reason="Opt-in real-model test: set RUN_REAL_MODEL=1 and GROQ_API_KEY to run.",
)
def test_real_model_first_three_two_model_comparison(tmp_path: Path) -> None:
    comparisons = [
        run_first_three(
            model_alias=alias,
            use_fake=False,
            log_dir=tmp_path / alias,
        )
        for alias in ("cheap-coder", "strong-planner")
    ]
    for comp in comparisons:
        assert comp.solved_count == 3, (
            f"{comp.model_alias} ({comp.model_id}) solved {comp.solved_count}/3: "
            f"{[(r.task_id, r.passed, r.reason) for r in comp.results]}"
        )
        for result in comp.results:
            assert result.visible_passed is True
            assert result.hidden_passed is True
            assert result.total_tokens > 0
            assert result.cost_usd > 0.0
            events = read_events(result.log_path)
            assert any(e.kind == EventKind.DONE for e in events)

