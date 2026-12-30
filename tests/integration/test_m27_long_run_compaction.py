from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.context.compaction import PROGRESS_NOTE_HEADER, CompactionConfig
from backend.harness.context.trim import estimate_tokens
from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.loop.runner import run_agent
from backend.harness.memory.fake import FakeMemoryStore
from backend.harness.tools import Dispatcher, ReadTool, ToolRegistry
from backend.harness.tools.finish import FinishTool
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.events import EventKind
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext


class _TaskInput(BaseModel):
    task_id: str = "task_m27_long"
    instruction: str = "Read all 34 chunk files and summarize."


class _FinishOutput(BaseModel):
    summary: str


class _AllowAllPolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


def test_long_run_over_30_steps_finishes_with_compaction(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    total_reads = 34
    for idx in range(1, total_reads + 1):
        (ws / f"chunk_{idx:02d}.txt").write_text(
            f"Chunk {idx:02d}: " + ("data_" * 80) + "\n",
            encoding="utf-8",
        )

    progress_path = tmp_path / "progress.md"
    log_path = tmp_path / "events.jsonl"
    window_tokens = 2_500
    compaction_cfg = CompactionConfig(
        context_window_tokens=window_tokens,
        trigger_ratio=0.75,
        keep_recent_turns=4,
        progress_file=progress_path,
        max_note_chars=1_500,
    )

    observed_prompt_tokens: list[int] = []
    step_counter = 0

    def _scripted_call(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> ModelReply:
        nonlocal step_counter
        step_counter += 1
        est = estimate_tokens(messages, tools)
        observed_prompt_tokens.append(est)
        assert est <= window_tokens, f"step {step_counter} exceeded window: {est} > {window_tokens}"

        if step_counter <= total_reads:
            return ModelReply(
                text=f"Reading chunk {step_counter:02d}.",
                tool_calls=[
                    ToolCall(
                        id=f"tc_{step_counter}",
                        name="read",
                        args={"path": f"chunk_{step_counter:02d}.txt"},
                    )
                ],
                usage=Usage(input_tokens=est, output_tokens=20, cost_usd=0.0001),
                stop_reason="tool_calls",
            )
        return ModelReply(
            text="Finished reading all chunks.",
            tool_calls=[
                ToolCall(
                    id=f"tc_{step_counter}",
                    name="finish",
                    args={"summary": "Processed all 34 chunks."},
                )
            ],
            usage=Usage(input_tokens=est, output_tokens=15, cost_usd=0.0001),
            stop_reason="tool_calls",
        )

    adapter = FakeModelAdapter([_scripted_call] * (total_reads + 1))
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(FinishTool(_FinishOutput))

    cfg = AgentConfig(
        name="developer",
        model="fake",
        prompt="Read every chunk file and finish.",
        tools=["read", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=45, token_cap=200_000, wall_seconds=60),
        checks=[],
        output_model="RunResult",
    )
    ctx = RunContext(
        model=adapter,
        tools=Dispatcher(reg),
        policy=_AllowAllPolicy(),
        memory=FakeMemoryStore(),
        events=JsonlEventLogger(log_path, run_id="run_m27_long", project_id="proj_m27"),
    )

    result = run_agent(
        cfg,
        _TaskInput(),
        ctx,
        workspace=str(ws),
        output_models={"RunResult": _FinishOutput},
        run_id="run_m27_long",
        project_id="proj_m27",
        compaction=compaction_cfg,
    )

    assert result.status == "done"
    assert len(adapter.calls) == 35
    assert max(observed_prompt_tokens) <= window_tokens
    assert progress_path.exists()
    saved_note = progress_path.read_text(encoding="utf-8")
    assert PROGRESS_NOTE_HEADER in saved_note
    assert "chunk_01.txt" in saved_note

    events = read_events(log_path)
    compact_events = [
        ev
        for ev in events
        if ev.kind == EventKind.CHECKPOINT and ev.data.get("stage") == "compact"
    ]
    assert len(compact_events) >= 2
