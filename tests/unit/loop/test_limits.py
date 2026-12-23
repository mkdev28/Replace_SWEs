from backend.harness.loop.limits import check_limits, remaining_max_tokens
from backend.harness.loop.state import LoopState
from backend.schemas.config import Limits
from backend.schemas.model import Usage


def _state(*, started_at: float = 100.0) -> LoopState:
    return LoopState(run_id="run_1", task_id="task_1", started_at=started_at)


def test_check_limits_max_steps() -> None:
    limits = Limits(max_steps=3)
    state = _state()
    state.steps = 2
    assert check_limits(state, limits, 101.0) is None
    state.steps = 3
    reason = check_limits(state, limits, 101.0)
    assert reason is not None and "max_steps" in reason


def test_check_limits_token_cap() -> None:
    limits = Limits(token_cap=100)
    state = _state()
    state.record_usage(Usage(input_tokens=60, output_tokens=39))
    assert check_limits(state, limits, 101.0) is None
    state.record_usage(Usage(input_tokens=1, output_tokens=0))
    reason = check_limits(state, limits, 101.0)
    assert reason is not None and "token_cap" in reason


def test_check_limits_wall_seconds() -> None:
    limits = Limits(wall_seconds=10)
    state = _state(started_at=100.0)
    assert check_limits(state, limits, 109.9) is None
    reason = check_limits(state, limits, 110.0)
    assert reason is not None and "wall_seconds" in reason


def test_check_limits_failed_finishes() -> None:
    limits = Limits(failed_finishes=2)
    state = _state()
    state.failed_finishes = 1
    assert check_limits(state, limits, 101.0) is None
    state.failed_finishes = 2
    reason = check_limits(state, limits, 101.0)
    assert reason is not None and "failed_finishes" in reason


def test_check_limits_repeated_error_twice_in_a_row() -> None:
    limits = Limits()
    state = _state()
    state.record_error("SyntaxError: invalid syntax")
    assert check_limits(state, limits, 101.0) is None
    state.record_error("ValueError: bad value")
    assert check_limits(state, limits, 101.0) is None
    state.record_error("ValueError: bad value")
    reason = check_limits(state, limits, 101.0)
    assert reason is not None and "repeated_error" in reason


def test_remaining_max_tokens_clamps_and_blocks_when_too_small() -> None:
    limits = Limits(token_cap=100)
    state = _state()
    state.total_tokens = 70
    assert remaining_max_tokens(state, limits, 4096, min_call_tokens=16) == 30

    state.total_tokens = 90
    assert remaining_max_tokens(state, limits, 4096, min_call_tokens=16) is None


def test_runner_lowers_max_tokens_to_remaining_budget() -> None:
    from backend.harness.adapters.fake import FakeModelAdapter
    from backend.harness.loop.runner import run_agent
    from backend.schemas.model import ModelReply, ToolCall
    from backend.schemas.run import RunContext
    from tests.unit.loop.fakes import FakePolicy, FakeTool, TaskInput, make_config

    model = FakeModelAdapter(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="fake_tool", args={"value": "a"})],
                usage=Usage(input_tokens=40, output_tokens=30),
            ),
            ModelReply(
                tool_calls=[ToolCall(id="c2", name="finish", args={"value": "ok"})],
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
        ]
    )
    ctx = RunContext(
        model=model,
        tools={"fake_tool": FakeTool("fake_tool"), "finish": FakeTool("finish")},
        policy=FakePolicy(),
    )
    result = run_agent(
        make_config(limits=Limits(token_cap=100)),
        TaskInput(),
        ctx,
        max_tokens=4096,
        min_call_tokens=16,
    )
    assert result.status == "done"
    assert model.calls[0].max_tokens == 100
    assert model.calls[1].max_tokens == 30
