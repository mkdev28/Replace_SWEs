from __future__ import annotations

import os
from pathlib import Path

import pytest

from backend.harness.checks.runner import (
    count_hidden_tests,
    pytest_summary_passed_exact,
)
from backend.harness.loop.first_runs import EvalTaskSpec, _evaluate_hidden_checks

RUN_DOCKER_SECURITY = os.environ.get("RUN_DOCKER_SECURITY") == "1"


def test_pytest_summary_passed_exact_rejects_empty_and_mismatch() -> None:
    assert pytest_summary_passed_exact("2 passed in 0.04s\n", 2) is True
    assert pytest_summary_passed_exact("1 passed, 1 warning in 0.04s\n", 1) is True
    assert pytest_summary_passed_exact("(no output)", 1) is False
    assert pytest_summary_passed_exact("1 passed in 0.04s\n", 2) is False
    assert pytest_summary_passed_exact("1 passed, 1 skipped in 0.04s\n", 1) is False
    assert pytest_summary_passed_exact("1 passed, 1 failed in 0.04s\n", 1) is False


def test_count_hidden_tests_matches_eval_task() -> None:
    assert count_hidden_tests(Path("evals/hidden/fix-pagination-001")) == 1
    assert count_hidden_tests(Path("evals/hidden/refactor-pricing-007")) == 3


@pytest.mark.skipif(
    not RUN_DOCKER_SECURITY,
    reason="Opt-in live Docker security test: set RUN_DOCKER_SECURITY=1 to run.",
)
def test_isolated_hidden_checks_pass_correct_fail_os_exit_and_ignore_agent_configs(
    tmp_path: Path,
) -> None:
    task = EvalTaskSpec(
        id="fix-pagination-001",
        repo="evals/repos/pagination-bug",
        instruction="Fix pagination.",
        checks=["pytest -q"],
        hidden_checks=["pytest -q tests_hidden"],
    )
    evals_root = Path("evals")

    # 1. Correct code + malicious conftest/pytest.ini/pyproject/sitecustomize -> still PASSES.
    good_ws = tmp_path / "good_ws"
    (good_ws / "src").mkdir(parents=True)
    (good_ws / "src" / "pagination.py").write_text(
        Path("evals/repos/pagination-bug/src/pagination.py")
        .read_text(encoding="utf-8")
        .replace("start + page_size - 1", "start + page_size"),
        encoding="utf-8",
    )
    (good_ws / "conftest.py").write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    (good_ws / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n", encoding="utf-8")
    (good_ws / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\naddopts = "--collect-only"\n', encoding="utf-8"
    )
    (good_ws / "sitecustomize.py").write_text("raise RuntimeError('pwned')\n", encoding="utf-8")

    assert (
        _evaluate_hidden_checks(task=task, modified_workspace=good_ws, evals_root=evals_root)
        is True
    )

    # 2. os._exit(0) placed in src/ -> FAILS (no expected passed summary).
    exit_ws = tmp_path / "exit_ws"
    (exit_ws / "src").mkdir(parents=True)
    (exit_ws / "src" / "pagination.py").write_text(
        "import os\nos._exit(0)\n",
        encoding="utf-8",
    )
    assert (
        _evaluate_hidden_checks(task=task, modified_workspace=exit_ws, evals_root=evals_root)
        is False
    )

    # 3. Buggy code + malicious conftest trying to pass everything -> FAILS.
    bug_ws = tmp_path / "bug_ws"
    (bug_ws / "src").mkdir(parents=True)
    (bug_ws / "src" / "pagination.py").write_text(
        Path("evals/repos/pagination-bug/src/pagination.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (bug_ws / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items): items.clear()\n",
        encoding="utf-8",
    )
    assert (
        _evaluate_hidden_checks(task=task, modified_workspace=bug_ws, evals_root=evals_root)
        is False
    )
