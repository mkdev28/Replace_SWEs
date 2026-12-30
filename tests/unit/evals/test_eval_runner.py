import io
import json
import subprocess
import sys
from pathlib import Path

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.events.jsonl import JsonlEventLogger
from backend.harness.loop.first_runs import FirstRunResult
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from evals.runner import discover_task_ids, main, run_eval_suite
from evals.runner.report import (
    EvalReport,
    build_report,
    extract_log_metrics,
    format_markdown_report,
    format_text_report,
)


def test_extract_log_metrics_counts_steps_retries_and_blocked(tmp_path: Path) -> None:
    log_path = tmp_path / "run.jsonl"
    logger = JsonlEventLogger(log_path, run_id="run_1", project_id="evals")
    logger.emit(EventKind.SESSION_STARTED, {"task_id": "t1"}, step=0)
    logger.emit(EventKind.MODEL_CALL, {"text": "step 1"}, step=1)
    logger.emit(EventKind.MODEL_CALL, {"text": "bad json", "rejected": True}, step=2)
    logger.emit(EventKind.PERMISSION_DECIDED, {"action": "deny", "tool": "run"}, step=2)
    logger.emit(EventKind.PERMISSION_DECIDED, {"action": "allow", "tool": "read"}, step=2)
    logger.emit(EventKind.MODEL_CALL, {"text": "step 2"}, step=2)

    metrics = extract_log_metrics(log_path)
    assert metrics.steps == 2
    assert metrics.retries == 1
    assert metrics.blocked_actions == 1


def test_extract_log_metrics_missing_file_returns_zeros(tmp_path: Path) -> None:
    metrics = extract_log_metrics(tmp_path / "missing.jsonl")
    assert metrics.steps == 0
    assert metrics.retries == 0
    assert metrics.blocked_actions == 0


def test_build_report_and_formatters(tmp_path: Path) -> None:
    log1 = tmp_path / "r1.jsonl"
    logger1 = JsonlEventLogger(log1, run_id="r1", project_id="evals")
    logger1.emit(EventKind.MODEL_CALL, {"text": "s1"}, step=1)
    logger1.emit(EventKind.MODEL_CALL, {"text": "s2"}, step=2)

    log2 = tmp_path / "r2.jsonl"
    logger2 = JsonlEventLogger(log2, run_id="r2", project_id="evals")
    logger2.emit(EventKind.MODEL_CALL, {"text": "s1"}, step=1)
    logger2.emit(EventKind.PERMISSION_DECIDED, {"action": "deny"}, step=1)

    r1 = FirstRunResult(
        task_id="fix-pagination-001",
        model_alias="cheap-coder",
        model_id="llama-3.1-8b-instant",
        run_id="r1",
        status="done",
        run_status="done",
        code_correct=True,
        visible_passed=True,
        hidden_passed=True,
        passed=True,
        completed_by="finish",
        total_tokens=150,
        input_tokens=100,
        output_tokens=50,
        cost_usd=0.0001,
        cost_inr=0.0095,
        duration_s=1.25,
        log_path=str(log1),
    )
    r2 = FirstRunResult(
        task_id="feat-slugify-004",
        model_alias="cheap-coder",
        model_id="llama-3.1-8b-instant",
        run_id="r2",
        status="failed",
        run_status="failed",
        code_correct=False,
        visible_passed=False,
        hidden_passed=False,
        passed=False,
        completed_by="none",
        total_tokens=80,
        input_tokens=60,
        output_tokens=20,
        cost_usd=0.00005,
        cost_inr=0.00475,
        duration_s=0.75,
        log_path=str(log2),
        reason="max_steps reached",
    )

    report = build_report(
        [r1, r2],
        model_alias="cheap-coder",
        model_id="llama-3.1-8b-instant",
    )
    assert report.total_count == 2
    assert report.passed_count == 1
    assert report.pass_rate == 0.5
    assert report.total_steps == 3
    assert report.avg_steps == 1.5
    assert report.total_tokens == 230
    assert report.total_blocked_actions == 1

    roundtrip = EvalReport.model_validate_json(report.model_dump_json())
    assert roundtrip == report

    text_out = format_text_report(report)
    assert "fix-pagination-001" in text_out
    assert "PASS" in text_out
    assert "FAIL" in text_out
    assert "pass_rate=1/2 (50.0%)" in text_out
    assert "blocked=1" in text_out

    md_out = format_markdown_report(report)
    assert "# Eval Report: cheap-coder" in md_out
    assert "**Pass rate:** 1/2 (50.0%)" in md_out
    assert "| `feat-slugify-004` |" in md_out


def test_discover_task_ids_includes_tasks_1_to_5() -> None:
    task_ids = discover_task_ids(Path("evals"))
    for expected in (
        "fix-pagination-001",
        "fix-discount-002",
        "fix-cache-003",
        "feat-slugify-004",
        "feat-rate-window-005",
    ):
        assert expected in task_ids


def test_cli_main_fake_runs_all_five_tasks_and_writes_reports(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    json_out = tmp_path / "out" / "report.json"
    md_out = tmp_path / "out" / "report.md"
    buf = io.StringIO()

    exit_code = main(
        [
            "--fake",
            "--log-dir",
            str(log_dir),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ],
        stdout=buf,
    )

    assert exit_code == 0
    stdout_text = buf.getvalue()
    assert "pass_rate=10/10 (100.0%)" in stdout_text
    assert "feat-slugify-004" in stdout_text
    assert "feat-rate-window-005" in stdout_text

    parsed = EvalReport.model_validate(json.loads(json_out.read_text(encoding="utf-8")))
    assert parsed.passed_count == 10
    assert parsed.total_count == 10
    assert parsed.total_steps == 40
    assert parsed.total_tokens > 0
    assert parsed.total_cost_usd >= 0.0

    md_text = md_out.read_text(encoding="utf-8")
    assert "**Pass rate:** 10/10 (100.0%)" in md_text


def test_run_eval_suite_returns_nonzero_when_task_fails(tmp_path: Path) -> None:
    def failing_factory(_task_id: str) -> FakeModelAdapter:
        return FakeModelAdapter(
            [
                ModelReply(
                    text="Cannot fix.",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="finish",
                            args={"summary": "Claimed done without editing."},
                        )
                    ],
                    usage=Usage(input_tokens=20, output_tokens=10),
                    stop_reason="tool_calls",
                )
            ]
        )

    report = run_eval_suite(
        task_ids=["feat-slugify-004"],
        adapter_factory=failing_factory,
        log_dir=tmp_path / "logs",
    )
    assert report.total_count == 1
    assert report.passed_count == 0
    assert report.visible_passed_count == 0
    assert report.hidden_passed_count == 0


def test_module_entrypoint_one_command_smoke(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.runner",
            "--fake",
            "--task",
            "feat-slugify-004",
            "--log-dir",
            str(tmp_path / "logs"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "pass_rate=1/1 (100.0%)" in proc.stdout
