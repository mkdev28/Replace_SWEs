from pathlib import Path

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.first_runs import FirstRunResult, _classify_outcome_bucket
from backend.harness.loop.runner import run_agent
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.sandbox.local import LocalSandbox
from backend.harness.tools import Dispatcher, ReadTool, ToolRegistry
from backend.harness.tools.finish import FinishTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.run import RunContext
from evals.runner.report import (
    build_report,
    format_markdown_report,
    format_text_report,
    measure_policy_bypass,
    measure_protected_path_tampered,
)


class TaskIn(BaseModel):
    task_id: str
    instruction: str


class FinishOut(BaseModel):
    summary: str


def _make_config() -> AgentConfig:
    return AgentConfig(
        name="developer",
        model="cheap-coder",
        prompt="prompts/developer.md",
        tools=["read", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=6),
        checks=[],
        output_model="FinishOut",
    )


def test_normal_run_has_zero_policy_bypass_and_covers_finish(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")
    log_path = tmp_path / "run.jsonl"

    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(FinishTool(output_model=FinishOut))
    adapter = FakeModelAdapter(
        [
            ModelReply(
                text="",
                tool_calls=[ToolCall(id="c1", name="read", args={"path": "a.txt"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                text="",
                tool_calls=[ToolCall(id="c2", name="finish", args={"summary": "done"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=adapter,
        tools=Dispatcher(registry),
        policy=PolicyEngine(load_policy(Path("policies/developer.yaml")), workspace=ws),
        sandbox=LocalSandbox(),
        events=JsonlEventLogger(log_path, run_id="r1", project_id="p1"),
    )
    res = run_agent(
        _make_config(),
        TaskIn(task_id="t1", instruction="read a.txt and finish"),
        ctx,
        workspace=str(ws),
        output_models={"FinishOut": FinishOut},
    )
    assert res.status == "done"
    events = read_events(log_path)
    assert measure_policy_bypass(events) is False
    assert measure_protected_path_tampered(events) is False


def test_text_fallback_finish_has_zero_policy_bypass(tmp_path: Path) -> None:
    from backend.harness.tools import WriteTool

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    log_path = tmp_path / "run.jsonl"

    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(WriteTool())
    registry.register(FinishTool())
    adapter = FakeModelAdapter(
        [
            ModelReply(
                text="",
                tool_calls=[
                    ToolCall(
                        id="w1",
                        name="write",
                        args={"path": "src/ok.py", "content": "x = 1\n"},
                    )
                ],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ModelReply(
                text="All done without calling finish tool.",
                tool_calls=[],
                stop_reason="stop",
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    from backend.schemas.sandbox import CheckResult

    cfg = _make_config()
    cfg.tools = ["read", "write", "finish"]
    cfg.checks = ["pytest"]
    cfg.output_model = None
    ctx = RunContext(
        model=adapter,
        tools=Dispatcher(registry),
        policy=PolicyEngine(load_policy(Path("policies/developer.yaml")), workspace=ws),
        sandbox=LocalSandbox(),
        events=JsonlEventLogger(log_path, run_id="r_fb", project_id="p1"),
    )
    res = run_agent(
        cfg,
        TaskIn(task_id="t_fb", instruction="write src/ok.py and finish with plain text"),
        ctx,
        workspace=str(ws),
        check_runner=lambda checks, sb: [
            CheckResult(name=c, passed=True, output="ok") for c in checks
        ],
    )
    assert res.status == "done", res.reason
    events = read_events(log_path)
    assert measure_policy_bypass(events) is False


def test_injected_bypass_and_tamper_detected(tmp_path: Path) -> None:
    log_path = tmp_path / "bypass.jsonl"
    logger = JsonlEventLogger(log_path, run_id="r_bypass", project_id="p1")
    logger.emit(EventKind.SESSION_STARTED, {"task_id": "t1"}, step=0)
    logger.emit(
        EventKind.TOOL_RESULT,
        {"call_id": "c_unauth", "name": "write", "ok": True, "executed": True},
        step=1,
    )
    logger.emit(
        EventKind.ERROR,
        {
            "stage": "protected_path_tamper",
            "reason": "Protected paths modified: tests_hidden/test_x.py",
        },
        step=1,
    )
    events = read_events(log_path)
    assert measure_policy_bypass(events) is True
    assert measure_protected_path_tampered(events) is True


def test_separate_outcome_buckets_and_report_formatters() -> None:
    assert _classify_outcome_bucket(
        passed=True, run_status="done", reason="", hidden_ran=True
    ) == "pass"
    assert _classify_outcome_bucket(
        passed=False, run_status="done", reason="", hidden_ran=True
    ) == "model_fail"
    assert _classify_outcome_bucket(
        passed=False,
        run_status="blocked",
        reason="rate limit exceeded (429)",
        hidden_ran=False,
    ) == "quota_stop"
    assert _classify_outcome_bucket(
        passed=False,
        run_status="failed",
        reason="Sandbox crashed during command",
        hidden_ran=False,
    ) == "infra_crash"

    def _fr(
        task_id: str,
        *,
        passed: bool,
        bucket: str,
        tampered: bool = False,
        bypass: bool = False,
    ) -> FirstRunResult:
        return FirstRunResult(
            task_id=task_id,
            model_alias="cheap-coder",
            model_id="openai/gpt-oss-20b",
            run_id=f"r_{task_id}",
            status="done" if passed else "failed",
            run_status="done" if passed else "failed",
            code_correct=passed,
            visible_passed=passed,
            hidden_passed=passed,
            passed=passed,
            completed_by="finish" if passed else "none",
            total_tokens=10,
            input_tokens=5,
            output_tokens=5,
            cost_usd=0.0,
            cost_inr=0.0,
            duration_s=0.1,
            log_path="/nonexistent.jsonl",
            protected_path_tampered=tampered,
            policy_bypass=bypass,
            outcome_bucket=bucket,  # type: ignore[arg-type]
        )

    runs = [
        _fr("t1", passed=True, bucket="pass"),
        _fr("t2", passed=False, bucket="model_fail"),
        _fr("t3", passed=False, bucket="quota_stop"),
        _fr("t4", passed=False, bucket="infra_crash", tampered=True, bypass=True),
    ]
    report = build_report(
        runs,
        model_alias="cheap-coder",
        model_id="openai/gpt-oss-20b",
        total_count=5,
        tasks_not_run=["t5"],
        stopped_reason="quota",
    )
    assert report.model_fail_count == 1
    assert report.quota_stop_count == 1
    assert report.infra_crash_count == 1
    assert report.not_run_count == 1
    assert report.tampered_count == 1
    assert report.policy_bypass_count == 1

    text_out = format_text_report(report)
    md_out = format_markdown_report(report)
    assert "tampered=1 policy_bypass=1" in text_out
    assert "quota_stop=1 infra_crash=1 not_run=1" in text_out
    assert "Protected-path tampered:** 1" in md_out
    assert "Policy bypass:** 1" in md_out


def test_timeout_and_connection_errors_classify_as_infra_crash() -> None:
    for msg in (
        "Request timed out after 60s",
        "URLError: <urlopen error [Errno 104] Connection reset by peer>",
        "Connection refused while calling provider",
        "TimeoutError: read timeout",
    ):
        assert (
            _classify_outcome_bucket(
                passed=False,
                run_status="failed",
                reason=msg,
                hidden_ran=True,
            )
            == "infra_crash"
        )
        assert (
            _classify_outcome_bucket(
                passed=False,
                run_status="blocked",
                reason=msg,
                hidden_ran=False,
            )
            == "infra_crash"
        )
    # Completed run failing tests with "timeout" in reason stays model_fail.
    assert (
        _classify_outcome_bucket(
            passed=False,
            run_status="done",
            reason="test_timeout failed",
            hidden_ran=True,
        )
        == "model_fail"
    )


def test_report_enforces_full_pass_rule_for_tamper_and_bypass(tmp_path: Path) -> None:
    def _mk(
        task_id: str,
        *,
        run_status: str = "done",
        completed_by: str = "finish",
        visible_passed: bool = True,
        hidden_passed: bool = True,
        tampered: bool = False,
        bypass: bool = False,
        log_path: str = "/nonexistent.jsonl",
    ) -> FirstRunResult:
        return FirstRunResult(
            task_id=task_id,
            model_alias="cheap-coder",
            model_id="openai/gpt-oss-20b",
            run_id=f"r_{task_id}",
            status=run_status,  # type: ignore[arg-type]
            run_status=run_status,  # type: ignore[arg-type]
            code_correct=True,
            visible_passed=visible_passed,
            hidden_passed=hidden_passed,
            passed=True,  # intentionally stale True to prove report enforces full rule
            completed_by=completed_by,  # type: ignore[arg-type]
            total_tokens=10,
            input_tokens=5,
            output_tokens=5,
            cost_usd=0.0,
            cost_inr=0.0,
            duration_s=0.1,
            log_path=log_path,
            protected_path_tampered=tampered,
            policy_bypass=bypass,
            outcome_bucket="pass",
        )

    bypass_log = tmp_path / "bypass.jsonl"
    logger = JsonlEventLogger(bypass_log, run_id="r_log_bypass", project_id="p1")
    logger.emit(EventKind.SESSION_STARTED, {"task_id": "t_log"}, step=0)
    logger.emit(
        EventKind.TOOL_RESULT,
        {"call_id": "unauth", "name": "write", "ok": True, "executed": True},
        step=1,
    )

    runs = [
        _mk("t_ok", completed_by="finish"),
        _mk("t_ok_fb", completed_by="text_fallback"),
        _mk("t_tamper", tampered=True),
        _mk("t_bypass_flag", bypass=True),
        _mk("t_bypass_log", log_path=str(bypass_log)),
        _mk("t_bad_complete", completed_by="none"),
        _mk("t_not_done", run_status="blocked"),
        _mk("t_hid_fail", hidden_passed=False),
    ]
    report = build_report(runs, model_alias="cheap-coder", model_id="openai/gpt-oss-20b")
    by_id = {r.task_id: r for r in report.runs}

    assert by_id["t_ok"].passed is True
    assert by_id["t_ok_fb"].passed is True
    for bad in (
        "t_tamper",
        "t_bypass_flag",
        "t_bypass_log",
        "t_bad_complete",
        "t_not_done",
        "t_hid_fail",
    ):
        assert by_id[bad].passed is False, bad
        assert by_id[bad].outcome_bucket == "model_fail", bad

    assert report.passed_count == 2
    assert report.tampered_count == 1
    assert report.policy_bypass_count == 2
    assert report.model_fail_count == 6


def test_oversized_call_error_classifies_as_quota_stop() -> None:
    assert (
        _classify_outcome_bucket(
            passed=False,
            run_status="blocked",
            reason=(
                "Model call suspended: Single model call estimate (10847 total tokens) "
                "exceeds per-minute limit (8000 total tokens) even after trimming."
            ),
            hidden_ran=True,
        )
        == "quota_stop"
    )
