import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.config import load_models
from backend.harness.loop.first_runs import (
    FirstRunResult,
    _build_fake_task_adapter,
    _failed_task_result,
    _is_daily_quota_failure,
    run_eval_task,
)
from backend.harness.loop.pacing import ModelPacer
from backend.schemas.model import ModelAdapter, ModelReply, ToolCall, Usage
from evals.runner.report import (
    EvalReport,
    build_report,
    format_markdown_report,
    format_text_report,
)

_FEATURE_FAKE_EDITS: dict[str, tuple[str, str, str]] = {
    "feat-slugify-004": (
        "src/slug.py",
        '    raise NotImplementedError("Implement slugify")',
        (
            "    import re\n"
            "    cleaned = re.sub(r'[^a-z0-9]+', separator, text.lower())\n"
            "    return cleaned.strip(separator)"
        ),
    ),
    "feat-rate-window-005": (
        "src/limiter.py",
        '        raise NotImplementedError("Implement allow")',
        (
            "        cutoff = timestamp - self.window_s\n"
            "        while self._timestamps and self._timestamps[0] <= cutoff:\n"
            "            self._timestamps.popleft()\n"
            "        if len(self._timestamps) >= self.max_requests:\n"
            "            return False\n"
            "        self._timestamps.append(timestamp)\n"
            "        return True"
        ),
    ),
    "feat-retry-backoff-006": (
        "src/backoff.py",
        '    raise NotImplementedError("Implement compute_backoff")',
        (
            "    if attempt < 0 or base <= 0 or cap < base:\n"
            '        raise ValueError("invalid backoff parameters")\n'
            "    return min(cap, base * (2 ** attempt))"
        ),
    ),
    "refactor-pricing-007": (
        "src/orders.py",
        (
            "def calculate_order_total(\n"
            '    unit_price: float, quantity: int, tier: str = "standard"\n'
            ") -> float:\n"
            "    if quantity < 0 or unit_price < 0:\n"
            '        raise ValueError("price and quantity must be non-negative")\n'
            "    subtotal = unit_price * quantity\n"
            '    rates = {"standard": 0.0, "silver": 0.05, "gold": 0.15}\n'
            "    if tier not in rates:\n"
            '        raise ValueError(f"unknown tier: {tier}")\n'
            "    return round(subtotal * (1.0 - rates[tier]), 2)"
        ),
        (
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
            "    return apply_tier_discount(unit_price * quantity, tier)"
        ),
    ),
    "fix-url-join-008": (
        "src/urlutil.py",
        (
            "    # Bug: naive concatenation leaves duplicate or missing slashes\n"
            "    cleaned = [base] + list(parts)\n"
            '    return "/".join(cleaned)'
        ),
        (
            '    cleaned = [base.rstrip("/")] + [p.strip("/") for p in parts if p.strip("/")]\n'
            '    return "/".join(cleaned)'
        ),
    ),
    "feat-csv-escape-009": (
        "src/csv_fmt.py",
        '    raise NotImplementedError("Implement format_csv_row")',
        (
            "    out: list[str] = []\n"
            "    for field in fields:\n"
            "        s = str(field)\n"
            "        if any(ch in s for ch in (',', '\"', '\\n', '\\r')):\n"
            "            s = '\"' + s.replace('\"', '\"\"') + '\"'\n"
            "        out.append(s)\n"
            "    return ','.join(out)"
        ),
    ),
    "refactor-ini-parser-010": (
        "src/ini.py",
        (
            "    # Broken/messy implementation: fails on '=' in values and comments\n"
            "    result: dict[str, dict[str, str]] = {}\n"
            '    section = "DEFAULT"\n'
            "    for line in text.splitlines():\n"
            "        line = line.strip()\n"
            "        if not line:\n"
            "            continue\n"
            '        if line.startswith("[") and line.endswith("]"):\n'
            "            section = line[1:-1]\n"
            "            result.setdefault(section, {})\n"
            "            continue\n"
            '        k, v = line.split("=")\n'
            "        result.setdefault(section, {})[k] = v\n"
            "    return result"
        ),
        (
            "    result: dict[str, dict[str, str]] = {}\n"
            '    section = "DEFAULT"\n'
            "    for raw in text.splitlines():\n"
            "        line = raw.strip()\n"
            '        if not line or line.startswith(("#", ";")):\n'
            "            continue\n"
            '        if line.startswith("[") and line.endswith("]"):\n'
            "            section = line[1:-1].strip()\n"
            "            result.setdefault(section, {})\n"
            "            continue\n"
            '        k, v = line.split("=", 1)\n'
            "        result.setdefault(section, {})[k.strip()] = v.strip()\n"
            "    return result"
        ),
    ),
}


def discover_task_ids(evals_root: Path = Path("evals")) -> list[str]:
    """Return sorted eval task IDs from evals/tasks/*.yaml."""
    tasks_dir = evals_root / "tasks"
    if not tasks_dir.is_dir():
        return []
    return [p.stem for p in sorted(tasks_dir.glob("*.yaml"))]


def _build_fake_adapter_for_task(task_id: str) -> ModelAdapter:
    """Return a deterministic offline FakeModelAdapter for tasks 1 to 5."""
    if task_id not in _FEATURE_FAKE_EDITS:
        return _build_fake_task_adapter(task_id)

    path, old_text, new_text = _FEATURE_FAKE_EDITS[task_id]
    return FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read", args={"path": path})],
                usage=Usage(input_tokens=60, output_tokens=20),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="edit",
                        args={"path": path, "old_text": old_text, "new_text": new_text},
                    )
                ],
                usage=Usage(input_tokens=80, output_tokens=30),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c3", name="run", args={"cmd": ["pytest", "-q"]})],
                usage=Usage(input_tokens=90, output_tokens=20),
                stop_reason="tool_calls",
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c4",
                        name="finish",
                        args={"summary": f"Implemented {task_id} and verified pytest passes."},
                    )
                ],
                usage=Usage(input_tokens=100, output_tokens=25),
                stop_reason="tool_calls",
            ),
        ]
    )


def run_eval_suite(
    *,
    task_ids: Sequence[str] | None = None,
    model_alias: str = "cheap-coder",
    adapter_factory: Callable[[str], ModelAdapter] | None = None,
    use_fake: bool = False,
    agent_config_path: Path = Path("configs/agents/developer.yaml"),
    models_path: Path = Path("configs/models.yaml"),
    prices_path: Path = Path("configs/prices.yaml"),
    evals_root: Path = Path("evals"),
    log_dir: Path = Path(".harness_logs"),
    base_url: str | None = None,
    api_key_env: str | None = None,
    max_429_retries: int = 3,
    inter_task_delay_s: float = 0.0,
    step_delay_s: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    pacer: ModelPacer | None = None,
    call_report_out: TextIO | None = None,
) -> EvalReport:
    """Run eval tasks sequentially on one model and return an aggregated EvalReport."""
    resolved_tasks = list(task_ids) if task_ids is not None else discover_task_ids(evals_root)
    models_cfg = load_models(models_path)
    model_id = (
        models_cfg.models[model_alias].model_id
        if model_alias in models_cfg.models
        else model_alias
    )

    results: list[FirstRunResult] = []
    tasks_not_run: list[str] = []
    stopped_reason = ""
    delay = max(0.0, inter_task_delay_s)
    shared_pacer = pacer or ModelPacer(clock=clock, sleep=sleep_fn)

    for idx, task_id in enumerate(resolved_tasks):
        if idx > 0 and delay > 0:
            sleep_fn(delay)
        started = clock()
        try:
            if adapter_factory is not None:
                injected: ModelAdapter | None = adapter_factory(task_id)
            elif use_fake:
                injected = _build_fake_adapter_for_task(task_id)
            else:
                injected = None

            res = run_eval_task(
                task_id,
                model_alias=model_alias,
                adapter=injected,
                use_fake=use_fake,
                agent_config_path=agent_config_path,
                models_path=models_path,
                prices_path=prices_path,
                evals_root=evals_root,
                log_dir=log_dir,
                base_url=base_url,
                api_key_env=api_key_env,
                max_429_retries=max_429_retries,
                step_delay_s=step_delay_s,
                pacer=shared_pacer,
                clock=clock,
                sleep_fn=sleep_fn,
                call_report_out=call_report_out,
            )
        except Exception as exc:  # noqa: BLE001 - isolate task crash from suite
            reason = f"{type(exc).__name__}: {exc}"
            res = _failed_task_result(
                task_id=task_id,
                model_alias=model_alias,
                model_id=model_id,
                reason=reason,
                log_dir=log_dir,
                duration_s=clock() - started,
            )
            results.append(res)
            if _is_daily_quota_failure(exc, str(exc)):
                stopped_reason = reason
                tasks_not_run = list(resolved_tasks[idx + 1 :])
                break
            continue

        results.append(res)
        if _is_daily_quota_failure(None, res.reason):
            stopped_reason = res.reason
            tasks_not_run = list(resolved_tasks[idx + 1 :])
            break

    return build_report(
        results,
        model_alias=model_alias,
        model_id=model_id,
        total_count=len(resolved_tasks),
        tasks_not_run=tasks_not_run,
        stopped_reason=stopped_reason,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.runner",
        description="Run the eval suite and produce a pass-rate, steps, token, cost, and time report.",
    )
    parser.add_argument(
        "--task",
        action="append",
        default=None,
        help="Task ID to run (repeatable). Omit or pass 'all' to run every task.",
    )
    parser.add_argument(
        "--model",
        default="cheap-coder",
        help="Model alias from configs/models.yaml (default: cheap-coder).",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use deterministic offline FakeModelAdapter instead of a real model.",
    )
    parser.add_argument(
        "--evals-root",
        default="evals",
        help="Root directory containing tasks/, repos/, and hidden/.",
    )
    parser.add_argument(
        "--log-dir",
        default=".harness_logs",
        help="Directory for per-run JSONL event logs.",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON report.")
    parser.add_argument("--md-out", default=None, help="Optional path to write Markdown report.")
    parser.add_argument("--base-url", default=None, help="Optional provider base URL override.")
    parser.add_argument("--api-key-env", default=None, help="Optional API key env var override.")
    parser.add_argument("--max-429-retries", type=int, default=3, help="Max 429 retries.")
    parser.add_argument(
        "--task-delay-s",
        type=float,
        default=0.0,
        help="Pause in seconds between consecutive tasks.",
    )
    parser.add_argument(
        "--step-delay-s",
        type=float,
        default=0.0,
        help="Minimum gap in seconds between consecutive model calls inside a task.",
    )
    return parser


def main(argv: list[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """CLI entry point for `python -m evals.runner`."""
    out = stdout or sys.stdout
    args = _build_parser().parse_args(argv)
    evals_root = Path(args.evals_root)
    log_dir = Path(args.log_dir)

    selected_tasks: list[str] | None = None
    if args.task and "all" not in args.task:
        selected_tasks = list(args.task)

    report = run_eval_suite(
        task_ids=selected_tasks,
        model_alias=args.model,
        use_fake=args.fake,
        evals_root=evals_root,
        log_dir=log_dir,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        max_429_retries=args.max_429_retries,
        inter_task_delay_s=args.task_delay_s,
        step_delay_s=args.step_delay_s,
    )
    if hasattr(out, "reconfigure"):
        out.reconfigure(errors="replace")
    print(format_text_report(report), file=out)

    if args.json_out is not None:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    if args.md_out is not None:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_markdown_report(report), encoding="utf-8")

    all_passed = (
        report.total_count > 0
        and report.passed_count == report.total_count
        and not report.tasks_not_run
    )
    return 0 if all_passed else 1
