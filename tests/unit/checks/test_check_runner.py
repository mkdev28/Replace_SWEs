import sys
from pathlib import Path

from backend.harness.checks.runner import CheckSpec, run_checks
from backend.harness.sandbox.local import LocalSandbox


def test_run_checks_passing_and_failing_commands(tmp_path: Path) -> None:
    sandbox = LocalSandbox()
    sandbox.start(str(tmp_path), "local")
    try:
        checks = [
            CheckSpec(
                name="pass_check",
                cmd=[sys.executable, "-c", "print('all good')"],
            ),
            CheckSpec(
                name="fail_check",
                cmd=[sys.executable, "-c", "import sys; print('boom'); sys.exit(1)"],
            ),
        ]
        results = run_checks(checks, sandbox)
        assert len(results) == 2
        assert results[0].name == "pass_check"
        assert results[0].passed is True
        assert "all good" in results[0].output

        assert results[1].name == "fail_check"
        assert results[1].passed is False
        assert "boom" in results[1].output
    finally:
        sandbox.stop()


def test_run_checks_timeout_gives_passed_false(tmp_path: Path) -> None:
    sandbox = LocalSandbox()
    sandbox.start(str(tmp_path), "local")
    try:
        checks = [
            CheckSpec(
                name="slow_check",
                cmd=[sys.executable, "-c", "import time; time.sleep(5)"],
                timeout_s=1,
            )
        ]
        results = run_checks(checks, sandbox)
        assert len(results) == 1
        assert results[0].passed is False
        assert "timed out" in results[0].output.lower()
    finally:
        sandbox.stop()


def test_run_checks_isolated_pytest_appends_noconftest(tmp_path: Path) -> None:
    sandbox = LocalSandbox()
    sandbox.start(str(tmp_path), "local")
    try:
        checks = [
            CheckSpec(
                name="protected_tests",
                cmd=[
                    sys.executable,
                    "-c",
                    "import sys; print('args:', sys.argv[1:])",
                ],
                isolated_pytest=True,
            )
        ]
        results = run_checks(checks, sandbox)
        assert results[0].passed is True
        assert "--noconftest" in results[0].output
    finally:
        sandbox.stop()
