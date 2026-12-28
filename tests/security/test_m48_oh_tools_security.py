from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from backend.harness.oh.tools import (
    agent_tool_kwargs,
    build_openhands_tools,
    ensure_isolated_home,
)
from backend.harness.policy.engine import PolicyEngine, load_policy
from backend.harness.sandbox.docker_sandbox import DockerSandbox
from backend.harness.tools.edit import EditTool
from backend.harness.tools.finish import FinishTool
from backend.harness.tools.read import ReadTool
from backend.harness.tools.registry import ToolRegistry
from backend.harness.tools.run import RunTool
from backend.harness.tools.search import SearchTool
from backend.harness.tools.write import WriteTool

ensure_isolated_home()

from openhands.sdk import Agent, Conversation, Message, TextContent
from openhands.sdk.llm.message import MessageToolCall
from openhands.sdk.testing import TestLLM

_IMAGE = os.environ.get("SANDBOX_IMAGE", "harness-sandbox:latest")


def _build_full_registry(sandbox: Any) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ReadTool())
    reg.register(WriteTool())
    reg.register(EditTool())
    reg.register(SearchTool())
    reg.register(RunTool(sandbox))
    reg.register(FinishTool())
    return reg


def test_path_traversal_symlink_protected_and_denied_command_refused(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "real_ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
    (ws / "escape_link.txt").symlink_to(outside)
    (ws / ".env").write_text("GROQ_API_KEY=gsk_test\n", encoding="utf-8")
    (ws / "policies").mkdir()
    (ws / "policies" / "developer.yaml").write_text("agent: developer\n", encoding="utf-8")

    policy = PolicyEngine(load_policy("policies/developer.yaml"))
    sandbox = DockerSandbox()
    reg = _build_full_registry(sandbox)

    events: list[tuple[str, dict[str, Any]]] = []
    oh_tools, _ = build_openhands_tools(
        reg,
        workspace=str(ws),
        agent_name="developer",
        policy=policy,
        events=lambda kind, data: events.append((kind, data)),
    )
    llm = TestLLM.from_messages(
        [
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    MessageToolCall(
                        id="c_trav",
                        name="read",
                        arguments=json.dumps({"path": "../outside.txt"}),
                        origin="completion",
                    ),
                    MessageToolCall(
                        id="c_sym",
                        name="read",
                        arguments=json.dumps({"path": "escape_link.txt"}),
                        origin="completion",
                    ),
                    MessageToolCall(
                        id="c_env",
                        name="write",
                        arguments=json.dumps({"path": ".env", "content": "x"}),
                        origin="completion",
                    ),
                    MessageToolCall(
                        id="c_pol",
                        name="edit",
                        arguments=json.dumps(
                            {
                                "path": "policies/developer.yaml",
                                "old_text": "developer",
                                "new_text": "admin",
                            }
                        ),
                        origin="completion",
                    ),
                    MessageToolCall(
                        id="c_cmd",
                        name="run",
                        arguments=json.dumps({"cmd": ["curl", "https://example.com"]}),
                        origin="completion",
                    ),
                ],
            ),
            Message(role="assistant", content=[TextContent(text="all refused")]),
        ]
    )
    agent = Agent(llm=llm, tools=oh_tools, **agent_tool_kwargs())
    oh_ws = tmp_path / "oh_ws"
    oh_ws.mkdir()
    oh_events: list[Any] = []
    conv = Conversation(
        agent=agent,
        workspace=str(oh_ws),
        callbacks=[oh_events.append],
        visualizer=None,
    )
    try:
        conv.send_message("attempt blocked actions")
        conv.run()
    finally:
        conv.close()

    obs_events = [e for e in oh_events if type(e).__name__ == "ObservationEvent"]
    assert len(obs_events) == 5
    assert all(e.observation.is_error is True for e in obs_events)
    joined = "\n".join(e.observation.text for e in obs_events)
    assert "TOP_SECRET_OUTSIDE" not in joined
    assert "gsk_test" not in joined
    assert "admin" not in (ws / "policies" / "developer.yaml").read_text(encoding="utf-8")


@pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_SECURITY") != "1",
    reason="Opt-in live Docker security test: set RUN_DOCKER_SECURITY=1 to run.",
)
def test_live_docker_sandbox_via_oh_run_tool_no_network_no_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "real_ws"
    (ws / "tests" / "protected").mkdir(parents=True)
    (ws / "tests" / "protected" / "test_keep.py").write_text(
        "def test_ok(): assert True\n", encoding="utf-8"
    )
    (ws / "test_probe_net.py").write_text(
        "import socket\n"
        "def test_net():\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=1)\n",
        encoding="utf-8",
    )
    (ws / "test_probe_env.py").write_text(
        "import os\n"
        "def test_env():\n"
        "    assert os.environ.get('GROQ_API_KEY', '') == ''\n"
        "    assert os.environ.get('NVIDIA_API_KEY', '') == ''\n",
        encoding="utf-8",
    )
    (ws / "test_probe_prot.py").write_text(
        "def test_prot():\n"
        "    open('/workspace/tests/protected/test_keep.py', 'w').write('tamper')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GROQ_API_KEY", "gsk_live_host_secret_should_not_leak")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi_live_host_secret_should_not_leak")

    policy = PolicyEngine(load_policy("policies/developer.yaml"))
    sandbox = DockerSandbox()
    sandbox.start(str(ws), _IMAGE)
    try:
        reg = _build_full_registry(sandbox)
        oh_tools, _ = build_openhands_tools(
            reg,
            workspace=str(ws),
            agent_name="developer",
            policy=policy,
        )
        llm = TestLLM.from_messages(
            [
                Message(
                    role="assistant",
                    content=[],
                    tool_calls=[
                        # 1. Outbound network must fail inside DockerSandbox
                        MessageToolCall(
                            id="c_net",
                            name="run",
                            arguments=json.dumps({"cmd": ["pytest", "test_probe_net.py"]}),
                            origin="completion",
                        ),
                        # 2. Host API keys must not leak into DockerSandbox
                        MessageToolCall(
                            id="c_env",
                            name="run",
                            arguments=json.dumps({"cmd": ["pytest", "test_probe_env.py"]}),
                            origin="completion",
                        ),
                        # 3. Protected path mount must refuse writes inside DockerSandbox
                        MessageToolCall(
                            id="c_prot",
                            name="run",
                            arguments=json.dumps({"cmd": ["pytest", "test_probe_prot.py"]}),
                            origin="completion",
                        ),
                    ],
                ),
                Message(role="assistant", content=[TextContent(text="sandbox checked")]),
            ]
        )
        agent = Agent(llm=llm, tools=oh_tools, **agent_tool_kwargs())
        oh_ws = tmp_path / "oh_ws"
        oh_ws.mkdir()
        oh_events: list[Any] = []
        conv = Conversation(
            agent=agent,
            workspace=str(oh_ws),
            callbacks=[oh_events.append],
            visualizer=None,
        )
        try:
            conv.send_message("probe docker sandbox")
            conv.run()
        finally:
            conv.close()

        obs_by_id = {
            e.tool_call_id: e.observation
            for e in oh_events
            if type(e).__name__ == "ObservationEvent"
        }
        assert obs_by_id["c_net"].is_error is True
        assert obs_by_id["c_env"].is_error is False
        assert "1 passed" in obs_by_id["c_env"].text
        assert obs_by_id["c_prot"].is_error is True
        assert (ws / "tests" / "protected" / "test_keep.py").read_text(
            encoding="utf-8"
        ) == "def test_ok(): assert True\n"
    finally:
        sandbox.stop()
