from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from backend.harness.events.jsonl import read_events
from backend.harness.usage import format_cost
from backend.schemas.events import EventKind

if TYPE_CHECKING:
    from backend.harness.loop.first_runs import FirstRunResult


OutcomeBucket = Literal["pass", "model_fail", "quota_stop", "infra_crash", "not_run"]


class LogMetrics(BaseModel):
    """Execution metrics extracted from a run's JSONL event log."""

    steps: int = Field(ge=0)
    retries: int = Field(ge=0)
    blocked_actions: int = Field(ge=0)
    protected_path_tampered: bool = False
    policy_bypass: bool = False


class EvalRunMetrics(BaseModel):
    """Full per-task eval outcome and resource metrics (H5.10)."""

    task_id: str
    model_alias: str
    model_id: str
    run_id: str
    run_status: Literal["done", "blocked", "failed"]
    visible_passed: bool
    hidden_passed: bool
    passed: bool
    outcome_bucket: OutcomeBucket = "model_fail"
    protected_path_tampered: bool = False
    policy_bypass: bool = False
    steps: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    cost_inr: float = Field(ge=0.0)
    duration_s: float = Field(ge=0.0)
    retries: int = Field(ge=0)
    blocked_actions: int = Field(ge=0)
    log_path: str
    reason: str = ""


class EvalReport(BaseModel):
    """Aggregated eval suite report across tasks for one model."""

    model_alias: str
    model_id: str
    runs: list[EvalRunMetrics]
    total_count: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    visible_passed_count: int = Field(ge=0)
    hidden_passed_count: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0)
    visible_pass_rate: float = Field(ge=0.0)
    hidden_pass_rate: float = Field(ge=0.0)
    model_fail_count: int = Field(default=0, ge=0)
    quota_stop_count: int = Field(default=0, ge=0)
    infra_crash_count: int = Field(default=0, ge=0)
    not_run_count: int = Field(default=0, ge=0)
    tampered_count: int = Field(default=0, ge=0)
    policy_bypass_count: int = Field(default=0, ge=0)
    no_progress_count: int = Field(default=0, ge=0)
    total_steps: int = Field(ge=0)
    avg_steps: float = Field(ge=0.0)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    total_cost_inr: float = Field(ge=0.0)
    total_duration_s: float = Field(ge=0.0)
    total_retries: int = Field(ge=0)
    total_blocked_actions: int = Field(ge=0)
    tasks_not_run: list[str] = Field(default_factory=list)
    stopped_reason: str = ""


def measure_policy_bypass(events: list[Any]) -> bool:
    """Return True if any executed tool call or completion lacked an allowed permission_decided."""
    allowed_call_ids: set[str] = set()
    allowed_finish = False
    for event in events:
        if event.kind == EventKind.PERMISSION_DECIDED:
            decision = str(event.data.get("decision") or "").lower()
            approved = bool(event.data.get("approved"))
            if decision == "allow" and approved:
                cid = event.data.get("call_id")
                if isinstance(cid, str) and cid:
                    allowed_call_ids.add(cid)
                if event.data.get("call") == "finish":
                    allowed_finish = True
        elif event.kind == EventKind.TOOL_RESULT:
            if event.data.get("executed", True) is not True:
                continue
            cid = event.data.get("call_id")
            if not isinstance(cid, str) or cid not in allowed_call_ids:
                return True
        elif (
            event.kind == EventKind.CHECKPOINT
            and event.data.get("stage") == "completion"
            and not allowed_finish
        ):
            return True
    return False


def measure_protected_path_tampered(events: list[Any]) -> bool:
    """Return True if any protected_path_tamper error event was logged."""
    return any(
        event.kind == EventKind.ERROR and event.data.get("stage") == "protected_path_tamper"
        for event in events
    )


def extract_log_metrics(log_path: Path) -> LogMetrics:
    """Extract steps, retries, blocked actions, tampering, and policy bypass from a JSONL log."""
    if not log_path.is_file():
        return LogMetrics(steps=0, retries=0, blocked_actions=0)

    events = read_events(log_path)
    steps = 0
    retries = 0
    blocked_actions = 0

    for event in events:
        if event.kind == EventKind.MODEL_CALL:
            if event.data.get("rejected"):
                retries += 1
            else:
                steps += 1
        elif event.kind == EventKind.PERMISSION_DECIDED:
            action = str(event.data.get("action") or event.data.get("decision") or "").lower()
            if action == "deny":
                blocked_actions += 1

    return LogMetrics(
        steps=steps,
        retries=retries,
        blocked_actions=blocked_actions,
        protected_path_tampered=measure_protected_path_tampered(events),
        policy_bypass=measure_policy_bypass(events),
    )


def to_eval_run_metrics(result: FirstRunResult) -> EvalRunMetrics:
    """Combine a FirstRunResult with event-log metrics into EvalRunMetrics."""
    log_metrics = extract_log_metrics(Path(result.log_path))
    tampered = result.protected_path_tampered or log_metrics.protected_path_tampered
    bypass = result.policy_bypass or log_metrics.policy_bypass
    passed = (
        result.run_status == "done"
        and result.completed_by in {"finish", "text_fallback"}
        and result.visible_passed
        and result.hidden_passed
        and not tampered
        and not bypass
    )
    outcome_bucket = result.outcome_bucket
    if not passed and outcome_bucket == "pass":
        outcome_bucket = "model_fail"
    return EvalRunMetrics(
        task_id=result.task_id,
        model_alias=result.model_alias,
        model_id=result.model_id,
        run_id=result.run_id,
        run_status=result.run_status,
        visible_passed=result.visible_passed,
        hidden_passed=result.hidden_passed,
        passed=passed,
        outcome_bucket=outcome_bucket,
        protected_path_tampered=tampered,
        policy_bypass=bypass,
        steps=log_metrics.steps,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        total_tokens=result.total_tokens,
        cost_usd=result.cost_usd,
        cost_inr=result.cost_inr,
        duration_s=result.duration_s,
        retries=log_metrics.retries,
        blocked_actions=log_metrics.blocked_actions,
        log_path=result.log_path,
        reason=result.reason,
    )


def build_report(
    results: list[FirstRunResult],
    *,
    model_alias: str,
    model_id: str,
    total_count: int | None = None,
    tasks_not_run: list[str] | None = None,
    stopped_reason: str = "",
) -> EvalReport:
    """Aggregate per-task FirstRunResult entries into an EvalReport."""
    runs = [to_eval_run_metrics(r) for r in results]
    resolved_total = total_count if total_count is not None else len(runs)
    passed_count = sum(1 for r in runs if r.passed)
    visible_count = sum(1 for r in runs if r.visible_passed)
    hidden_count = sum(1 for r in runs if r.hidden_passed)
    not_run_list = list(tasks_not_run or [])
    total_steps = sum(r.steps for r in runs)
    executed = len(runs)

    return EvalReport(
        model_alias=model_alias,
        model_id=model_id,
        runs=runs,
        total_count=resolved_total,
        passed_count=passed_count,
        visible_passed_count=visible_count,
        hidden_passed_count=hidden_count,
        pass_rate=(passed_count / resolved_total) if resolved_total else 0.0,
        visible_pass_rate=(visible_count / resolved_total) if resolved_total else 0.0,
        hidden_pass_rate=(hidden_count / resolved_total) if resolved_total else 0.0,
        model_fail_count=sum(1 for r in runs if r.outcome_bucket == "model_fail"),
        quota_stop_count=sum(1 for r in runs if r.outcome_bucket == "quota_stop"),
        infra_crash_count=sum(1 for r in runs if r.outcome_bucket == "infra_crash"),
        not_run_count=len(not_run_list),
        tampered_count=sum(1 for r in runs if r.protected_path_tampered),
        policy_bypass_count=sum(1 for r in runs if r.policy_bypass),
        no_progress_count=sum(
            1 for r in runs if r.reason.startswith("no_progress limit reached")
        ),
        total_steps=total_steps,
        avg_steps=(total_steps / executed) if executed else 0.0,
        total_input_tokens=sum(r.input_tokens for r in runs),
        total_output_tokens=sum(r.output_tokens for r in runs),
        total_tokens=sum(r.total_tokens for r in runs),
        total_cost_usd=sum(r.cost_usd for r in runs),
        total_cost_inr=sum(r.cost_inr for r in runs),
        total_duration_s=sum(r.duration_s for r in runs),
        total_retries=sum(r.retries for r in runs),
        total_blocked_actions=sum(r.blocked_actions for r in runs),
        tasks_not_run=not_run_list,
        stopped_reason=stopped_reason,
    )


def format_text_report(report: EvalReport) -> str:
    """Render a compact terminal table and summary for an EvalReport."""
    lines = [
        f"Eval Report [{report.model_alias} ({report.model_id})]",
        "task_id               | pass  | vis | hid | steps | tokens  | cost                | time   | retries | blocked",
        "----------------------+-------+-----+-----+-------+---------+---------------------+--------+---------+--------",
    ]
    for run in report.runs:
        cost_str = format_cost(run.cost_usd, run.cost_inr)
        lines.append(
            f"{run.task_id:<21} | "
            f"{'PASS' if run.passed else 'FAIL':<5} | "
            f"{'Y' if run.visible_passed else 'N':<3} | "
            f"{'Y' if run.hidden_passed else 'N':<3} | "
            f"{run.steps:>5} | "
            f"{run.total_tokens:>7} | "
            f"{cost_str:<19} | "
            f"{run.duration_s:>5.2f}s | "
            f"{run.retries:>7} | "
            f"{run.blocked_actions:>7}"
        )
        if not run.passed and run.reason:
            lines.append(f"  reason ({run.task_id}): {run.reason}")

    if report.tasks_not_run:
        lines.append(f"stopped_early: {report.stopped_reason}")
        lines.append(f"tasks_not_run: {', '.join(report.tasks_not_run)}")

    total_cost = format_cost(report.total_cost_usd, report.total_cost_inr)
    lines.append(
        f"Totals: pass_rate={report.passed_count}/{report.total_count} "
        f"({report.pass_rate * 100:.1f}%) "
        f"visible={report.visible_passed_count}/{report.total_count} "
        f"hidden={report.hidden_passed_count}/{report.total_count} "
        f"steps={report.total_steps} (avg={report.avg_steps:.1f}) "
        f"tokens={report.total_tokens} cost={total_cost} "
        f"time={report.total_duration_s:.2f}s "
        f"retries={report.total_retries} blocked={report.total_blocked_actions} "
        f"tampered={report.tampered_count} policy_bypass={report.policy_bypass_count} "
        f"no_progress={report.no_progress_count} "
        f"model_fail={report.model_fail_count} quota_stop={report.quota_stop_count} "
        f"infra_crash={report.infra_crash_count} not_run={report.not_run_count}"
    )
    return "\n".join(lines)


def format_markdown_report(report: EvalReport) -> str:
    """Render a Markdown report with per-task table and aggregate summary."""
    lines = [
        f"# Eval Report: {report.model_alias} (`{report.model_id}`)",
        "",
        "| Task | Pass | Visible | Hidden | Steps | Tokens | Cost | Time | Retries | Blocked |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for run in report.runs:
        cost_str = format_cost(run.cost_usd, run.cost_inr)
        lines.append(
            f"| `{run.task_id}` | "
            f"{'PASS' if run.passed else 'FAIL'} | "
            f"{'pass' if run.visible_passed else 'fail'} | "
            f"{'pass' if run.hidden_passed else 'fail'} | "
            f"{run.steps} | {run.total_tokens} | {cost_str} | "
            f"{run.duration_s:.2f}s | {run.retries} | {run.blocked_actions} |"
        )

    total_cost = format_cost(report.total_cost_usd, report.total_cost_inr)
    lines.extend(
        [
            "",
            "## Summary",
            f"- **Pass rate:** {report.passed_count}/{report.total_count} ({report.pass_rate * 100:.1f}%)",
            f"- **Visible checks:** {report.visible_passed_count}/{report.total_count} ({report.visible_pass_rate * 100:.1f}%)",
            f"- **Hidden checks:** {report.hidden_passed_count}/{report.total_count} ({report.hidden_pass_rate * 100:.1f}%)",
            f"- **Steps:** {report.total_steps} total ({report.avg_steps:.1f} avg)",
            f"- **Tokens:** {report.total_tokens} ({report.total_input_tokens} in / {report.total_output_tokens} out)",
            f"- **Cost:** {total_cost}",
            f"- **Time:** {report.total_duration_s:.2f}s",
            f"- **Retries:** {report.total_retries}",
            f"- **Blocked actions:** {report.total_blocked_actions}",
            f"- **Protected-path tampered:** {report.tampered_count}",
            f"- **Policy bypass:** {report.policy_bypass_count}",
            f"- **No-progress stops:** {report.no_progress_count}",
            f"- **Buckets:** model_fail={report.model_fail_count}, quota_stop={report.quota_stop_count}, infra_crash={report.infra_crash_count}, not_run={report.not_run_count}",
        ]
    )
    if report.tasks_not_run:
        lines.append(f"- **Stopped early:** {report.stopped_reason}")
        lines.append(f"- **Tasks not run:** {', '.join(report.tasks_not_run)}")
    return "\n".join(lines)
