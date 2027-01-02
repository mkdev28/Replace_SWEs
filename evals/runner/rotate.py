from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from pydantic import BaseModel, Field

from backend.harness.config import load_models
from backend.harness.loop.first_runs import resolve_provider_endpoint
from evals.runner.report import EvalReport, EvalRunMetrics, OutcomeBucket
from evals.runner.runner import discover_task_ids

_RETRYABLE_BUCKETS = frozenset({"quota_stop", "infra_crash"})


class KeySlot(BaseModel):
    """Named API key slot (value is never logged or serialized)."""

    label: str
    env_var: str
    secret: str = Field(repr=False)


class AttemptRecord(BaseModel):
    """One recorded execution attempt of a (task_id, rep) slot."""

    task_id: str
    rep: int = Field(ge=1)
    attempt: int = Field(ge=1)
    key_label: str
    outcome_bucket: OutcomeBucket
    passed: bool
    visible_passed: bool
    hidden_passed: bool
    steps: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    duration_s: float = 0.0
    reason: str = ""
    json_path: str
    md_path: str
    log_path: str = ""
    exit_code: int = 0


class MergedEvalSummary(BaseModel):
    """Canonical merged summary across all (task_id, rep) slots."""

    prefix: str
    model_alias: str
    model_id: str
    provider: str
    total_slots: int
    completed_slots: int
    passed_slots: int
    visible_passed_slots: int
    hidden_passed_slots: int
    median_visible_per_rep: float
    median_hidden_per_rep: float
    median_passed_per_rep: float
    no_progress_stops: int = 0
    h13_2_met: bool
    canonical_runs: list[AttemptRecord]
    all_attempts: list[AttemptRecord]
    exhausted_keys: list[str] = Field(default_factory=list)


def _timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


def _clock_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a `.env` file without mutating `os.environ`."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def load_key_slots(
    provider: str,
    api_key_env: str,
    *,
    env_file: Path = Path(".env"),
    environ: dict[str, str] | None = None,
) -> list[KeySlot]:
    """Load numbered `<ENV>_1..N` keys (falling back to `<ENV>`) from `.env` and environment."""
    source: dict[str, str] = {}
    source.update(parse_dotenv(env_file))
    active_env = environ if environ is not None else dict(os.environ)
    for k, v in active_env.items():
        if v:
            source[k] = v

    prefix = f"{api_key_env}_"
    numbered: list[tuple[int, str, str]] = []
    for k, v in source.items():
        if not v or not k.startswith(prefix):
            continue
        suffix = k[len(prefix) :]
        if suffix.isdigit():
            numbered.append((int(suffix), k, v))

    numbered.sort(key=lambda item: item[0])
    seen_secrets: set[str] = set()
    slots: list[KeySlot] = []
    for idx, env_name, secret in numbered:
        if secret in seen_secrets:
            continue
        seen_secrets.add(secret)
        slots.append(
            KeySlot(
                label=f"{provider.lower()}_key_{idx}",
                env_var=env_name,
                secret=secret,
            )
        )

    if not slots and source.get(api_key_env):
        slots.append(
            KeySlot(
                label=f"{provider.lower()}_key_default",
                env_var=api_key_env,
                secret=source[api_key_env],
            )
        )
    return slots


class KeyPool:
    """Thread-safe round-robin API key pool with exhaustion tracking."""

    def __init__(self, slots: Sequence[KeySlot]) -> None:
        if not slots:
            raise ValueError("KeyPool requires at least one API key slot.")
        self._lock = threading.Lock()
        self._slots = list(slots)
        self._ring: deque[KeySlot] = deque(slots)
        self._exhausted: set[str] = set()

    @property
    def total_keys(self) -> int:
        return len(self._slots)

    def healthy_count(self) -> int:
        with self._lock:
            return len(self._slots) - len(self._exhausted)

    def exhausted_labels(self) -> list[str]:
        with self._lock:
            return sorted(self._exhausted)

    def acquire(self) -> KeySlot | None:
        with self._lock:
            for _ in range(len(self._ring)):
                slot = self._ring.popleft()
                self._ring.append(slot)
                if slot.label not in self._exhausted:
                    return slot
            return None

    def mark_exhausted(self, label: str) -> bool:
        """Mark a key label exhausted; returns True if newly marked."""
        with self._lock:
            if label in self._exhausted:
                return False
            self._exhausted.add(label)
            return True


def _attempt_from_report(
    *,
    task_id: str,
    rep: int,
    attempt: int,
    key_label: str,
    json_path: Path,
    md_path: Path,
    exit_code: int,
    elapsed_s: float,
    fallback_reason: str = "",
) -> AttemptRecord:
    if json_path.is_file():
        report = EvalReport.model_validate_json(json_path.read_text(encoding="utf-8"))
        run: EvalRunMetrics | None = next(
            (r for r in report.runs if r.task_id == task_id),
            report.runs[0] if report.runs else None,
        )
        if run is not None:
            return AttemptRecord(
                task_id=task_id,
                rep=rep,
                attempt=attempt,
                key_label=key_label,
                outcome_bucket=run.outcome_bucket,
                passed=run.passed,
                visible_passed=run.visible_passed,
                hidden_passed=run.hidden_passed,
                steps=run.steps,
                total_tokens=run.total_tokens,
                cost_usd=run.cost_usd,
                cost_inr=run.cost_inr,
                duration_s=run.duration_s or elapsed_s,
                reason=run.reason,
                json_path=str(json_path),
                md_path=str(md_path),
                log_path=run.log_path,
                exit_code=exit_code,
            )
    return AttemptRecord(
        task_id=task_id,
        rep=rep,
        attempt=attempt,
        key_label=key_label,
        outcome_bucket="infra_crash",
        passed=False,
        visible_passed=False,
        hidden_passed=False,
        duration_s=elapsed_s,
        reason=fallback_reason or f"Eval subprocess exited with code {exit_code} and no report.",
        json_path=str(json_path),
        md_path=str(md_path),
        exit_code=exit_code,
    )


def merge_attempts(
    *,
    prefix: str,
    model_alias: str,
    model_id: str,
    provider: str,
    planned_slots: Sequence[tuple[str, int]],
    all_attempts: Sequence[AttemptRecord],
    exhausted_keys: Sequence[str] = (),
) -> MergedEvalSummary:
    """Select the latest canonical attempt per `(task_id, rep)` and compute medians."""
    latest_by_slot: dict[tuple[str, int], AttemptRecord] = {}
    for rec in all_attempts:
        latest_by_slot[(rec.task_id, rec.rep)] = rec

    canonical: list[AttemptRecord] = []
    reps = sorted({rep for _, rep in planned_slots})
    for slot in planned_slots:
        if slot in latest_by_slot:
            canonical.append(latest_by_slot[slot])

    vis_per_rep = [
        sum(1 for r in canonical if r.rep == rep and r.visible_passed) for rep in reps
    ]
    hid_per_rep = [
        sum(1 for r in canonical if r.rep == rep and r.hidden_passed) for rep in reps
    ]
    pass_per_rep = [
        sum(1 for r in canonical if r.rep == rep and r.passed) for rep in reps
    ]

    median_vis = float(statistics.median(vis_per_rep)) if vis_per_rep else 0.0
    median_hid = float(statistics.median(hid_per_rep)) if hid_per_rep else 0.0
    median_pass = float(statistics.median(pass_per_rep)) if pass_per_rep else 0.0
    completed_slots = sum(
        1 for r in canonical if r.outcome_bucket not in {"quota_stop", "infra_crash", "not_run"}
    )
    h13_2_met = (
        len(canonical) == len(planned_slots)
        and completed_slots == len(planned_slots)
        and median_vis >= 7.0
        and median_hid >= 5.0
    )

    return MergedEvalSummary(
        prefix=prefix,
        model_alias=model_alias,
        model_id=model_id,
        provider=provider,
        total_slots=len(planned_slots),
        completed_slots=completed_slots,
        passed_slots=sum(1 for r in canonical if r.passed),
        visible_passed_slots=sum(1 for r in canonical if r.visible_passed),
        hidden_passed_slots=sum(1 for r in canonical if r.hidden_passed),
        median_visible_per_rep=median_vis,
        median_hidden_per_rep=median_hid,
        median_passed_per_rep=median_pass,
        no_progress_stops=sum(
            1 for r in canonical if r.reason.startswith("no_progress limit reached")
        ),
        h13_2_met=h13_2_met,
        canonical_runs=canonical,
        all_attempts=list(all_attempts),
        exhausted_keys=list(exhausted_keys),
    )


def format_merged_markdown(summary: MergedEvalSummary) -> str:
    """Render a merged Markdown table with one canonical row per `(task_id, rep)`."""
    lines = [
        f"# Merged Eval Report: {summary.prefix} ({summary.model_alias} / `{summary.model_id}`)",
        "",
        f"- **Slots completed:** {summary.completed_slots}/{summary.total_slots}",
        f"- **Passed slots:** {summary.passed_slots}/{summary.total_slots}",
        f"- **Median visible / rep:** {summary.median_visible_per_rep:.1f}",
        f"- **Median hidden / rep:** {summary.median_hidden_per_rep:.1f}",
        f"- **Median pass / rep:** {summary.median_passed_per_rep:.1f}",
        f"- **No-progress stops:** {summary.no_progress_stops}",
        f"- **H13 #2 met:** {'YES' if summary.h13_2_met else 'NO'}",
        f"- **Total attempts recorded:** {len(summary.all_attempts)}",
        f"- **Exhausted key slots:** {', '.join(summary.exhausted_keys) if summary.exhausted_keys else 'none'}",
        "",
        "| Task | Rep | Attempt | Key Slot | Bucket | Vis | Hid | Steps | Tokens | Cost | Time |",
        "|---|---:|---:|---|---|---|---|---:|---:|---|---:|",
    ]
    for r in summary.canonical_runs:
        lines.append(
            f"| `{r.task_id}` | {r.rep} | {r.attempt} | `{r.key_label}` | "
            f"`{r.outcome_bucket}` | {'Y' if r.visible_passed else 'N'} | "
            f"{'Y' if r.hidden_passed else 'N'} | {r.steps} | {r.total_tokens} | "
            f"${r.cost_usd:.4f} / INR {r.cost_inr:.4f} | {r.duration_s:.1f}s |"
        )
    return "\n".join(lines)


SubprocessRunner = Callable[
    [list[str], dict[str, str]],
    tuple[int, str],
]


def _default_subprocess_runner(cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
    )
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return proc.returncode, (tail[-1] if tail else "")


def run_parallel_eval(
    *,
    model_alias: str,
    task_ids: Sequence[str],
    reps: int,
    workers: int,
    prefix: str,
    out_dir: Path,
    log_dir: Path,
    env_file: Path = Path(".env"),
    models_path: Path = Path("configs/models.yaml"),
    max_reruns: int = 2,
    max_429_retries: int = 3,
    step_delay_s: float = 0.0,
    retry_backoff_s: float = 20.0,
    stagger_s: float = 1.0,
    key_slots: Sequence[KeySlot] | None = None,
    runner_fn: SubprocessRunner = _default_subprocess_runner,
    sleep_fn: Callable[[float], None] = time.sleep,
    stdout: TextIO | None = None,
) -> MergedEvalSummary:
    """Execute `(task_id, rep)` eval slots in parallel with per-worker key rotation."""
    out = stdout or sys.stdout
    print_lock = threading.Lock()
    attempts_lock = threading.Lock()

    def _log(msg: str) -> None:
        with print_lock:
            print(msg, file=out, flush=True)

    models_cfg = load_models(models_path)
    if model_alias not in models_cfg.models:
        raise ValueError(f"Unknown model alias: {model_alias}")
    spec = models_cfg.models[model_alias]
    _, api_key_env = resolve_provider_endpoint(spec.provider)

    slots_list = (
        list(key_slots)
        if key_slots is not None
        else load_key_slots(spec.provider, api_key_env, env_file=env_file)
    )
    if not slots_list:
        raise RuntimeError(
            f"No API keys found for {api_key_env} (checked {env_file} and environment)."
        )

    pool = KeyPool(slots_list)
    planned_slots: list[tuple[str, int]] = [
        (task_id, rep) for rep in range(1, reps + 1) for task_id in task_ids
    ]
    total_slots = len(planned_slots)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    labels = ", ".join(s.label for s in slots_list)
    _log(
        f"[rotate] model={model_alias} provider={spec.provider} key_env={api_key_env} "
        f"keys_loaded={len(slots_list)} slots=[{labels}]"
    )
    _log(
        f"[rotate] tasks={len(task_ids)} reps={reps} total_slots={total_slots} "
        f"workers={min(workers, len(slots_list))} max_reruns={max_reruns} out_dir={out_dir}"
    )

    all_attempts: list[AttemptRecord] = []

    max_workers = max(1, min(workers, len(slots_list), max(1, total_slots)))

    def _run_slot(slot_index: int, task_id: str, rep: int) -> list[AttemptRecord]:
        if stagger_s > 0 and max_workers > 1 and slot_index <= max_workers and slot_index > 1:
            sleep_fn(stagger_s * (slot_index - 1))
        local_attempts: list[AttemptRecord] = []
        for attempt_num in range(1, max_reruns + 2):
            key = pool.acquire()
            if key is None:
                _log(
                    f"[{_clock_hms()}] NOKEY  [{slot_index}/{total_slots}] "
                    f"task={task_id} rep={rep} all keys exhausted"
                )
                ts = _timestamp()
                rec = AttemptRecord(
                    task_id=task_id,
                    rep=rep,
                    attempt=attempt_num,
                    key_label="none",
                    outcome_bucket="not_run",
                    passed=False,
                    visible_passed=False,
                    hidden_passed=False,
                    reason="All API keys exhausted.",
                    json_path=str(out_dir / f"{prefix}_r{rep}_{task_id}_a{attempt_num}_{ts}.json"),
                    md_path=str(out_dir / f"{prefix}_r{rep}_{task_id}_a{attempt_num}_{ts}.md"),
                    exit_code=1,
                )
                local_attempts.append(rec)
                break

            ts = _timestamp()
            base_name = f"{prefix}_r{rep}_{task_id}_a{attempt_num}_{ts}"
            json_path = out_dir / f"{base_name}.json"
            md_path = out_dir / f"{base_name}.md"
            cmd = [
                sys.executable,
                "-m",
                "evals.runner",
                "--model",
                model_alias,
                "--task",
                task_id,
                "--log-dir",
                str(log_dir),
                "--json-out",
                str(json_path),
                "--md-out",
                str(md_path),
                "--max-429-retries",
                str(max_429_retries),
                "--step-delay-s",
                str(step_delay_s),
            ]
            env = dict(os.environ)
            env[api_key_env] = key.secret

            _log(
                f"[{_clock_hms()}] START  [{slot_index}/{total_slots}] "
                f"task={task_id} rep={rep} attempt={attempt_num} key={key.label}"
            )
            t0 = time.monotonic()
            rc, tail = runner_fn(cmd, env)
            elapsed = time.monotonic() - t0
            rec = _attempt_from_report(
                task_id=task_id,
                rep=rep,
                attempt=attempt_num,
                key_label=key.label,
                json_path=json_path,
                md_path=md_path,
                exit_code=rc,
                elapsed_s=elapsed,
                fallback_reason=tail,
            )
            local_attempts.append(rec)

            _log(
                f"[{_clock_hms()}] DONE   [{slot_index}/{total_slots}] "
                f"task={task_id} rep={rep} attempt={attempt_num} key={key.label} "
                f"bucket={rec.outcome_bucket} vis={'Y' if rec.visible_passed else 'N'} "
                f"hid={'Y' if rec.hidden_passed else 'N'} steps={rec.steps} "
                f"tokens={rec.total_tokens} cost=${rec.cost_usd:.4f} time={rec.duration_s:.1f}s"
            )

            if rec.outcome_bucket == "quota_stop":
                newly = pool.mark_exhausted(key.label)
                if newly:
                    _log(
                        f"[{_clock_hms()}] QUOTA  {key.label} marked exhausted "
                        f"(healthy remaining: {pool.healthy_count()})"
                    )
            if rec.outcome_bucket not in _RETRYABLE_BUCKETS or attempt_num > max_reruns:
                break
            _log(
                f"[{_clock_hms()}] RETRY  [{slot_index}/{total_slots}] "
                f"task={task_id} rep={rep} next_attempt={attempt_num + 1} "
                f"reason={rec.outcome_bucket} backoff={retry_backoff_s:.1f}s"
            )
            if retry_backoff_s > 0:
                sleep_fn(retry_backoff_s)

        with attempts_lock:
            all_attempts.extend(local_attempts)
        return local_attempts

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_run_slot, idx, task_id, rep)
            for idx, (task_id, rep) in enumerate(planned_slots, start=1)
        ]
        for fut in as_completed(futures):
            fut.result()

    summary = merge_attempts(
        prefix=prefix,
        model_alias=model_alias,
        model_id=spec.model_id,
        provider=spec.provider,
        planned_slots=planned_slots,
        all_attempts=all_attempts,
        exhausted_keys=pool.exhausted_labels(),
    )
    merged_json = out_dir / f"{prefix}_merged_{total_slots}.json"
    merged_md = out_dir / f"{prefix}_merged_{total_slots}.md"
    merged_json.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    merged_md.write_text(format_merged_markdown(summary), encoding="utf-8")
    _log(
        f"[rotate] MERGED {summary.completed_slots}/{summary.total_slots} completed | "
        f"passed={summary.passed_slots} median_vis={summary.median_visible_per_rep:.1f} "
        f"median_hid={summary.median_hidden_per_rep:.1f} h13_2={'YES' if summary.h13_2_met else 'NO'}"
    )
    _log(f"[rotate] wrote {merged_json} and {merged_md}")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.runner.rotate",
        description="Run eval tasks in parallel across numbered API keys from .env with live progress.",
    )
    parser.add_argument("--model", default="cheap-coder", help="Model alias from configs/models.yaml.")
    parser.add_argument(
        "--task",
        action="append",
        default=None,
        help="Task ID to run (repeatable). Omit to run all tasks in evals/tasks/.",
    )
    parser.add_argument("--reps", type=int, default=1, help="Repetitions per task (default: 1).")
    parser.add_argument("--workers", type=int, default=3, help="Parallel worker count (default: 3).")
    parser.add_argument("--prefix", default="batch", help="Output filename prefix.")
    parser.add_argument("--out-dir", default="evals/reports", help="Directory for reports.")
    parser.add_argument("--log-dir", default=".harness_logs", help="Directory for event logs.")
    parser.add_argument("--env-file", default=".env", help="Path to .env file.")
    parser.add_argument("--max-reruns", type=int, default=2, help="Max reruns for quota/infra.")
    parser.add_argument("--max-429-retries", type=int, default=3, help="429 retries per task.")
    parser.add_argument("--step-delay-s", type=float, default=0.0, help="Min delay between calls.")
    parser.add_argument(
        "--retry-backoff-s",
        type=float,
        default=20.0,
        help="Seconds to sleep before retrying quota_stop/infra_crash (default: 20.0).",
    )
    parser.add_argument(
        "--stagger-s",
        type=float,
        default=1.0,
        help="Initial per-worker stagger in seconds (default: 1.0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    task_ids = list(args.task) if args.task else discover_task_ids()
    summary = run_parallel_eval(
        model_alias=args.model,
        task_ids=task_ids,
        reps=args.reps,
        workers=args.workers,
        prefix=args.prefix,
        out_dir=Path(args.out_dir),
        log_dir=Path(args.log_dir),
        env_file=Path(args.env_file),
        max_reruns=args.max_reruns,
        max_429_retries=args.max_429_retries,
        step_delay_s=args.step_delay_s,
        retry_backoff_s=args.retry_backoff_s,
        stagger_s=args.stagger_s,
    )
    return 0 if summary.completed_slots == summary.total_slots else 1


if __name__ == "__main__":
    raise SystemExit(main())
