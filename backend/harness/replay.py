import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.harness.adapters.recorded import (
    RecordedModelAdapter,
    extract_replies_from_events,
)
from backend.harness.context.compaction import CompactionConfig
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.runner import CheckRunner, run_agent
from backend.harness.state import RebuiltRunState, rebuild_run_state
from backend.harness.usage import PriceTable
from backend.schemas.config import AgentConfig
from backend.schemas.events import EventKind
from backend.schemas.memory import MemoryStore
from backend.schemas.policy import Policy
from backend.schemas.run import RunContext, RunResult
from backend.schemas.sandbox import Sandbox


class ReplayResult(BaseModel):
    """Outcome of replaying a logged run through `run_agent`."""

    original_run_id: str | None = None
    replay_run_id: str
    original_state: RebuiltRunState
    replay_state: RebuiltRunState
    run_result: RunResult
    states_match: bool
    replies_replayed: int


def _states_match(original: RebuiltRunState, replayed: RebuiltRunState) -> bool:
    return (
        original.state == replayed.state
        and original.step == replayed.step
        and original.input_tokens == replayed.input_tokens
        and original.output_tokens == replayed.output_tokens
        and abs(original.cost_usd - replayed.cost_usd) <= 1e-9
    )


def _run_replay_with_log(
    *,
    target_log: Path,
    recorded_adapter: RecordedModelAdapter,
    config: AgentConfig,
    inputs: BaseModel,
    tools: Any,
    policy: Policy,
    workspace: str,
    sandbox: Sandbox | None,
    approvals: Any,
    memory: MemoryStore | None,
    check_runner: CheckRunner | None,
    output_models: dict[str, type[BaseModel]] | None,
    replay_run_id: str,
    project_id: str,
    max_tokens: int,
    min_call_tokens: int,
    no_progress_threshold: int,
    compaction: CompactionConfig | None = None,
    prices: PriceTable | None = None,
) -> tuple[RunResult, RebuiltRunState]:
    logger = JsonlEventLogger(
        target_log,
        run_id=replay_run_id,
        project_id=project_id,
    )
    ctx = RunContext(
        model=recorded_adapter,
        tools=tools,
        policy=policy,
        sandbox=sandbox,
        events=logger,
        approvals=approvals,
        memory=memory,
    )
    run_result = run_agent(
        config,
        inputs,
        ctx,
        workspace=workspace,
        check_runner=check_runner,
        output_models=output_models,
        max_tokens=max_tokens,
        min_call_tokens=min_call_tokens,
        no_progress_threshold=no_progress_threshold,
        run_id=replay_run_id,
        project_id=project_id,
        prices=prices,
        compaction=compaction,
    )
    replay_events = read_events(target_log)
    return run_result, rebuild_run_state(replay_events)


def _effective_events_for_replay(events: list[Any]) -> list[Any]:
    """Drop uncheckpointed events rolled back by a subsequent resume checkpoint."""
    from backend.schemas.events import EventKind

    effective: list[Any] = []
    last_cp_pos: int | None = None
    for ev in events:
        if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "resume":
            if last_cp_pos is not None:
                effective = effective[: last_cp_pos + 1]
            else:
                # No step_checkpoint before resume: keep only up to the initial session_started.
                kept: list[Any] = []
                for prev in effective:
                    kept.append(prev)
                    if prev.kind == EventKind.SESSION_STARTED:
                        break
                effective = kept
            effective.append(ev)
            continue
        effective.append(ev)
        if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "step_checkpoint":
            last_cp_pos = len(effective) - 1
    return effective


def replay_run(
    log_path: Path | str,
    config: AgentConfig,
    inputs: BaseModel,
    *,
    tools: Any,
    policy: Policy,
    workspace: str,
    sandbox: Sandbox | None = None,
    approvals: Any = None,
    memory: MemoryStore | None = None,
    check_runner: CheckRunner | None = None,
    output_models: dict[str, type[BaseModel]] | None = None,
    replay_log_path: Path | str | None = None,
    replay_run_id: str | None = None,
    project_id: str | None = None,
    max_tokens: int = 4096,
    min_call_tokens: int = 16,
    no_progress_threshold: int = 2,
    compaction: CompactionConfig | None = None,
    prices: PriceTable | None = None,
) -> ReplayResult:
    """Replay a logged run via `RecordedModelAdapter` and compare final states."""
    source_path = Path(log_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Event log not found: {source_path}")

    raw_events = read_events(source_path)
    has_resume = any(
        ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "resume"
        for ev in raw_events
    )
    original_events = _effective_events_for_replay(raw_events)
    original_state = rebuild_run_state(original_events)
    if has_resume:
        effective_steps = sum(
            1 for ev in original_events if ev.kind == EventKind.MODEL_CALL
        )
        original_state = original_state.model_copy(update={"step": effective_steps})
    replies = extract_replies_from_events(original_events)
    recorded_adapter = RecordedModelAdapter(replies)

    resolved_run_id = replay_run_id or f"{original_state.run_id or 'run'}_replay"
    resolved_project_id = (
        project_id if project_id is not None else (original_state.project_id or "default")
    )

    if replay_log_path is not None:
        run_result, replay_state = _run_replay_with_log(
            target_log=Path(replay_log_path),
            recorded_adapter=recorded_adapter,
            config=config,
            inputs=inputs,
            tools=tools,
            policy=policy,
            workspace=workspace,
            sandbox=sandbox,
            approvals=approvals,
            memory=memory,
            check_runner=check_runner,
            output_models=output_models,
            replay_run_id=resolved_run_id,
            project_id=resolved_project_id,
            max_tokens=max_tokens,
            min_call_tokens=min_call_tokens,
            no_progress_threshold=no_progress_threshold,
            compaction=compaction,
            prices=prices,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="harness_replay_") as tmp_dir:
            run_result, replay_state = _run_replay_with_log(
                target_log=Path(tmp_dir) / "replay_events.jsonl",
                recorded_adapter=recorded_adapter,
                config=config,
                inputs=inputs,
                tools=tools,
                policy=policy,
                workspace=workspace,
                sandbox=sandbox,
                approvals=approvals,
                memory=memory,
                check_runner=check_runner,
                output_models=output_models,
                replay_run_id=resolved_run_id,
                project_id=resolved_project_id,
                max_tokens=max_tokens,
                min_call_tokens=min_call_tokens,
                no_progress_threshold=no_progress_threshold,
                compaction=compaction,
                prices=prices,
            )

    return ReplayResult(
        original_run_id=original_state.run_id,
        replay_run_id=resolved_run_id,
        original_state=original_state,
        replay_state=replay_state,
        run_result=run_result,
        states_match=_states_match(original_state, replay_state),
        replies_replayed=len(recorded_adapter.calls),
    )


__all__ = [
    "ReplayResult",
    "extract_replies_from_events",
    "replay_run",
]
