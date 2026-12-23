import io
import json
from pathlib import Path

from backend.harness.cli import run_cli
from backend.harness.events import read_events
from backend.schemas.events import EventKind


def test_cli_runs_with_fake_model_and_writes_jsonl(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hi", encoding="utf-8")
    log_path = tmp_path / "logs" / "fake_run.jsonl"
    buf = io.StringIO()

    code = run_cli(
        [
            "--fake",
            "--task",
            "Inspect workspace",
            "--workspace",
            str(tmp_path),
            "--log-file",
            str(log_path),
            "--run-id",
            "run_test_1",
        ],
        stdout=buf,
    )

    assert code == 0
    out = buf.getvalue()
    assert "run_id=run_test_1" in out
    assert "status=done" in out
    assert log_path.exists()

    events = read_events(log_path)
    kinds = [e.kind for e in events]
    assert kinds[0] == EventKind.SESSION_STARTED
    assert EventKind.MODEL_CALL in kinds
    assert EventKind.TOOL_RESULT in kinds
    assert kinds[-1] == EventKind.DONE


def test_cli_runs_with_script_and_reports_failed_run(tmp_path: Path) -> None:
    script_path = tmp_path / "script.json"
    script_path.write_text(
        json.dumps(
            [
                {
                    "text": "I have no tool calls.",
                    "tool_calls": [],
                    "usage": {"input_tokens": 5, "output_tokens": 5},
                    "stop_reason": "stop",
                }
            ]
        ),
        encoding="utf-8",
    )
    log_path = tmp_path / "blocked.jsonl"
    buf = io.StringIO()

    code = run_cli(
        [
            "--script",
            str(script_path),
            "--task",
            "Will exhaust fake replies",
            "--workspace",
            str(tmp_path),
            "--log-file",
            str(log_path),
        ],
        stdout=buf,
    )

    assert code == 1
    assert "status=failed" in buf.getvalue()
    events = read_events(log_path)
    assert events[0].kind == EventKind.SESSION_STARTED
    assert events[-1].kind == EventKind.ERROR
