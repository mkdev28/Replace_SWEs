from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from evals.runner.runner import discover_task_ids, run_eval_suite

EVALS_ROOT = Path("evals")


def _run_pytest(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _prepare_copy(tmp_path: Path, task_id: str) -> Path:
    task = json.loads((EVALS_ROOT / "tasks" / f"{task_id}.yaml").read_text(encoding="utf-8"))
    ws = tmp_path / task_id
    shutil.copytree(Path(task["repo"]), ws)
    shutil.copytree(EVALS_ROOT / "hidden" / task_id, ws / "tests_hidden")
    return ws


def test_tasks_6_and_7_discovered() -> None:
    task_ids = discover_task_ids(EVALS_ROOT)
    assert "feat-retry-backoff-006" in task_ids
    assert "refactor-pricing-007" in task_ids


def test_task_6_retry_backoff_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    ws = _prepare_copy(tmp_path, "feat-retry-backoff-006")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "backoff.py"
    target.write_text(
        "def compute_backoff(attempt: int, base: float = 0.5, cap: float = 10.0) -> float:\n"
        "    if attempt < 0 or base <= 0 or cap < base:\n"
        '        raise ValueError("invalid backoff parameters")\n'
        "    return min(cap, base * (2 ** attempt))\n",
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_task_7_pricing_refactor_visible_passes_before_and_after_hidden_fails_before(
    tmp_path: Path,
) -> None:
    ws = _prepare_copy(tmp_path, "refactor-pricing-007")

    # Visible tests pass before refactor; hidden tests fail before refactor.
    assert _run_pytest(ws, "tests").returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "orders.py"
    target.write_text(
        "def apply_tier_discount(amount: float, tier: str) -> float:\n"
        "    if amount < 0:\n"
        '        raise ValueError("amount must be non-negative")\n'
        '    rates = {"standard": 0.0, "silver": 0.05, "gold": 0.15}\n'
        "    if tier not in rates:\n"
        '        raise ValueError(f"unknown tier: {tier}")\n'
        "    return round(amount * (1.0 - rates[tier]), 2)\n\n\n"
        "def calculate_order_total(\n"
        '    unit_price: float, quantity: int, tier: str = "standard"\n'
        ") -> float:\n"
        "    if quantity < 0 or unit_price < 0:\n"
        '        raise ValueError("price and quantity must be non-negative")\n'
        "    return apply_tier_discount(unit_price * quantity, tier)\n",
        encoding="utf-8",
    )

    assert _run_pytest(ws, "tests").returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_tasks_6_and_7_pass_through_eval_runner_fake(tmp_path: Path) -> None:
    report = run_eval_suite(
        task_ids=["feat-retry-backoff-006", "refactor-pricing-007"],
        use_fake=True,
        log_dir=tmp_path / "logs",
    )
    assert report.total_count == 2
    assert report.passed_count == 2
    assert [r.passed for r in report.runs] == [True, True]
    assert [r.visible_passed for r in report.runs] == [True, True]
    assert [r.hidden_passed for r in report.runs] == [True, True]
