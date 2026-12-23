from pathlib import Path

from pydantic import BaseModel

from backend.harness.adapters.fake import FakeModelAdapter
from backend.harness.config import load_agent_config
from backend.harness.loop.runner import run_agent
from backend.harness.tools import Dispatcher, ReadTool, ToolRegistry, WriteTool
from backend.harness.tools.finish import FinishTool
from backend.harness.usage import load_prices
from backend.schemas.config import AgentConfig, Limits
from backend.schemas.model import ModelReply, ToolCall, Usage
from backend.schemas.policy import Decision
from backend.schemas.run import RunContext


class _DummyInput(BaseModel):
    task_id: str
    instruction: str


class _AllowAllPolicy:
    def check(self, agent: str, call: ToolCall) -> Decision:
        return Decision(action="allow")


def test_developer_config_and_prices_use_migrated_groq_models() -> None:
    loaded = load_agent_config(Path("configs/agents/developer.yaml"))
    assert loaded.primary_model.model_id == "openai/gpt-oss-20b"
    assert loaded.escalate_model is not None
    assert loaded.escalate_model.model_id == "openai/gpt-oss-120b"
    assert loaded.config.checks == ["pytest -q"]
    assert loaded.config.output_model == "CliFinishOutput"

    prices = load_prices(Path("configs/prices.yaml"))
    assert "openai/gpt-oss-20b" in prices.models
    assert "openai/gpt-oss-120b" in prices.models
    assert "llama-3.1-8b-instant" in prices.models


def test_run_agent_loads_prompt_trims_output_tracks_changed_files_and_logs_usage(
    tmp_path: Path,
) -> None:
    big_file = tmp_path / "big.txt"
    big_file.write_text("x" * 6000, encoding="utf-8")

    registry = ToolRegistry()
    registry.register(ReadTool())
    registry.register(WriteTool())
    registry.register(FinishTool())

    captured_messages: list[list[dict]] = []
    events: list[tuple[str, dict]] = []

    class _CapturingFake(FakeModelAdapter):
        def call(self, messages, tools, *, model, max_tokens, temperature=0.0):
            captured_messages.append(list(messages))
            return super().call(
                messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

    adapter = _CapturingFake(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read", args={"path": "big.txt"})],
                usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.001),
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="write",
                        args={"path": "out.txt", "content": "ok"},
                    )
                ],
                usage=Usage(input_tokens=20, output_tokens=5, cost_usd=0.002),
            ),
            ModelReply(
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="finish",
                        args={"task_id": "t1", "status": "done", "run_id": "r1", "summary": "done"},
                    )
                ],
                usage=Usage(input_tokens=15, output_tokens=5, cost_usd=0.001),
            ),
        ]
    )

    cfg = AgentConfig(
        name="developer",
        model="openai/gpt-oss-20b",
        prompt="prompts/developer.md",
        tools=["read", "write", "finish"],
        permissions="policies/developer.yaml",
        limits=Limits(max_steps=10),
        checks=[],
        output_model="RunResult",
    )
    ctx = RunContext(
        model=adapter,
        tools=Dispatcher(registry),
        policy=_AllowAllPolicy(),
        events=lambda kind, data: events.append((kind, data)),
    )
    res = run_agent(
        cfg,
        _DummyInput(task_id="t1", instruction="fix"),
        ctx,
        workspace=str(tmp_path),
        run_id="r1",
    )

    assert res.status == "done"
    assert res.changed_files == ["out.txt"]
    assert "Developer Agent" in captured_messages[0][0]["content"]
    tool_msgs = [m for m in captured_messages[1] if m.get("role") == "tool"]
    assert "[truncated" in tool_msgs[0]["content"]
    model_events = [data for kind, data in events if kind == "model_call"]
    assert model_events[0]["input_tokens"] == 10
    assert model_events[0]["output_tokens"] == 5
    assert model_events[0]["cost_usd"] == 0.001
