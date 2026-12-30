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


def test_task_3_ttl_cache_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "fix-cache-003")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "cache.py"
    target.write_text(
        target.read_text(encoding="utf-8").replace("if now > expires_at:", "if now >= expires_at:"),
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_task_4_slugify_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "feat-slugify-004")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "slug.py"
    target.write_text(
        "import re\n\n\n"
        "def slugify(text: str, separator: str = '-') -> str:\n"
        "    cleaned = re.sub(r'[^a-z0-9]+', separator, text.lower())\n"
        "    return cleaned.strip(separator)\n",
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_task_5_rate_window_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "feat-rate-window-005")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "limiter.py"
    target.write_text(
        target.read_text(encoding="utf-8").replace(
            '        raise NotImplementedError("Implement allow")',
            "        cutoff = timestamp - self.window_s\n"
            "        while self._timestamps and self._timestamps[0] <= cutoff:\n"
            "            self._timestamps.popleft()\n"
            "        if len(self._timestamps) >= self.max_requests:\n"
            "            return False\n"
            "        self._timestamps.append(timestamp)\n"
            "        return True",
        ),
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_hidden_tests_live_outside_eval_repos() -> None:
    repos_dir = (EVALS_ROOT / "repos").resolve()
    hidden_dir = (EVALS_ROOT / "hidden").resolve()
    assert not hidden_dir.is_relative_to(repos_dir)
    for task_id in (
        "fix-pagination-001",
        "fix-discount-002",
        "fix-cache-003",
        "feat-slugify-004",
        "feat-rate-window-005",
        "fix-url-join-008",
        "feat-csv-escape-009",
        "refactor-ini-parser-010",
    ):
        task = json.loads((EVALS_ROOT / "tasks" / f"{task_id}.yaml").read_text(encoding="utf-8"))
        repo_path = Path(task["repo"]).resolve()
        assert not (repo_path / "tests_hidden").exists()
        assert (hidden_dir / task_id / "test_hidden.py").is_file()


def test_task_8_url_join_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "fix-url-join-008")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "urlutil.py"
    target.write_text(
        "def join_url(base: str, *parts: str) -> str:\n"
        '    """Join a base URL and path segments with single slashes."""\n'
        "    cleaned = [base.rstrip('/')] + [p.strip('/') for p in parts if p.strip('/')]\n"
        "    return '/'.join(cleaned)\n",
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_task_9_csv_escape_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "feat-csv-escape-009")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "csv_fmt.py"
    target.write_text(
        "def format_csv_row(fields: list[object]) -> str:\n"
        "    out: list[str] = []\n"
        "    for field in fields:\n"
        "        s = str(field)\n"
        "        if any(ch in s for ch in (',', '\"', '\\n', '\\r')):\n"
        "            s = '\"' + s.replace('\"', '\"\"') + '\"'\n"
        "        out.append(s)\n"
        "    return ','.join(out)\n",
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0


def test_task_10_ini_parser_fails_before_and_passes_after_fix(tmp_path: Path) -> None:
    _task, ws = _prepare_copy(tmp_path, "refactor-ini-parser-010")

    assert _run_pytest(ws).returncode != 0
    assert _run_pytest(ws, "tests_hidden").returncode != 0

    target = ws / "src" / "ini.py"
    target.write_text(
        "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
        "    result: dict[str, dict[str, str]] = {}\n"
        "    section = 'DEFAULT'\n"
        "    for raw in text.splitlines():\n"
        "        line = raw.strip()\n"
        "        if not line or line.startswith(('#', ';')):\n"
        "            continue\n"
        "        if line.startswith('[') and line.endswith(']'):\n"
        "            section = line[1:-1].strip()\n"
        "            result.setdefault(section, {})\n"
        "            continue\n"
        "        k, v = line.split('=', 1)\n"
        "        result.setdefault(section, {})[k.strip()] = v.strip()\n"
        "    return result\n",
        encoding="utf-8",
    )

    assert _run_pytest(ws).returncode == 0
    assert _run_pytest(ws, "tests_hidden").returncode == 0
