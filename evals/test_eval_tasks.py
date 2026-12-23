import json
import shutil
import subprocess
import sys
from pathlib import Path

EVALS_ROOT = Path(__file__).resolve().parent


def _run_pytest(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _prepare_copy(tmp_path: Path, task_id: str) -> tuple[dict, Path]:
    task = json.loads((EVALS_ROOT / "tasks" / f"{task_id}.yaml").read_text(encoding="utf-8"))
    repo_src = Path(task["repo"])
    ws = tmp_path / task_id
    shutil.copytree(repo_src, ws)
    shutil.copytree(EVALS_ROOT / "hidden" / task_id, ws / "tests_hidden")
    return task, ws


def test_task_1_pagination_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "fix-pagination-001")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "pagination.py"
    target.write_text(
        target.read_text(encoding="utf-8").replace("start + page_size - 1", "start + page_size"),
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_task_2_discount_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "fix-discount-002")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "pricing.py"
    target.write_text(
        target.read_text(encoding="utf-8").replace(
            "round(price - (percent / 100), 2)",
            "round(price * (1 - percent / 100), 2)",
        ),
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0
