import sys
from pathlib import Path

from backend.harness.context.trim import trim_output
from backend.harness.sandbox.local import LocalSandbox


def test_trim_output_keeps_short_text_unchanged() -> None:
    text = "hello world"
    assert trim_output(text, head_chars=20, tail_chars=20) == text


def test_trim_output_truncates_middle_with_head_and_tail_notice() -> None:
    text = ("A" * 50) + ("M" * 100) + ("Z" * 50)
    trimmed = trim_output(text, head_chars=20, tail_chars=20)
    assert trimmed.startswith("A" * 20)
    assert trimmed.endswith("Z" * 20)
    assert "[truncated 160 chars]" in trimmed


def test_local_sandbox_runs_in_temp_copy_without_mutating_original(
    tmp_path: Path,
) -> None:
    orig_file = tmp_path / "note.txt"
    orig_file.write_text("original", encoding="utf-8")

    sandbox = LocalSandbox()
    sandbox.start(str(tmp_path), "local")
    try:
        res = sandbox.exec(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; Path('note.txt').write_text('modified'); print('ok')",
            ],
            timeout_s=5,
        )
        assert res.exit_code == 0
        assert not res.timed_out
        assert res.stdout.strip() == "ok"
        assert orig_file.read_text(encoding="utf-8") == "original"
    finally:
        sandbox.stop()


def test_local_sandbox_timeout_sets_timed_out_true(tmp_path: Path) -> None:
    sandbox = LocalSandbox()
    sandbox.start(str(tmp_path), "local")
    try:
        res = sandbox.exec(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout_s=1,
        )
        assert res.timed_out is True
        assert res.exit_code == -1
    finally:
        sandbox.stop()
